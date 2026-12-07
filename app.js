
let RDKit = null;
let model = null;

const FEATMORGAN_BITS = 2048;
const MACCS_BITS = 167;
const N_FEATURES = FEATMORGAN_BITS + MACCS_BITS; // 2215

// 初始化
async function initialize() {
    const result = document.getElementById("result");
    result.innerText = "Loading RDKit and model...";

    try {
        RDKit = await initRDKitModule();
        console.log("RDKit initialized successfully.");

        const response = await fetch("./model.json", { cache: "no-store" });
        if (!response.ok) {
            throw new Error("无法加载 model.json");
        }
        model = await response.json();

        if (model.n_features !== N_FEATURES) {
            throw new Error(
                `模型需要 ${model.n_features} 维特征，` +
                `当前配置为 ${N_FEATURES} 维`
            );
        }
        if (!Array.isArray(model.classes) || model.classes.length !== 2) {
            throw new Error("model.json 不是二分类模型");
        }

        result.innerText =
            `Model loaded (${model.n_estimators} trees, ` +
            `threshold=${model.threshold}). Ready to predict.`;
        document.getElementById("predictBtn").disabled = false;

    } catch (error) {
        result.innerText = "Initialization error: " + error.message;
        console.error(error);
    }
}

// SMILES -> FeatMorgan2 (2048) + MACCS (167) = 2215
function smilesToFingerprint(smiles) {
    const mol = RDKit.get_mol(smiles);
    if (!mol) {
        throw new Error("Invalid SMILES");
    }

    try {
        // FeatMorgan2: pharmacophore-invariant Morgan (FCFP4).
        // Requires the locally built RDKit WASM with useFeatures support.
        const featMorgan = mol.get_morgan_fp(JSON.stringify({
            radius: 2,
            nBits: FEATMORGAN_BITS,
            useFeatures: true
        }));
        const maccs = mol.get_maccs_fp();

        const featMorganArray = Array.from(featMorgan, x => Number(x));
        const maccsArray = Array.from(maccs, x => Number(x));

        if (featMorganArray.length !== FEATMORGAN_BITS) {
            throw new Error(
                `FeatMorgan 维度 ${featMorganArray.length}，` +
                `期望 ${FEATMORGAN_BITS}`
            );
        }
        if (maccsArray.length !== MACCS_BITS) {
            throw new Error(
                `MACCS 维度 ${maccsArray.length}，期望 ${MACCS_BITS}`
            );
        }

        return [...featMorganArray, ...maccsArray];
    } finally {
        mol.delete();
    }
}

// 单棵树的正类概率：叶节点 [负类权重, 正类权重] 归一化
function treePositiveProbability(tree, features, posIdx) {
    let node = 0;

    while (tree.children_left[node] !== -1) {
        const featureIndex = tree.feature[node];
        const threshold = tree.threshold[node];
        node = features[featureIndex] <= threshold
            ? tree.children_left[node]
            : tree.children_right[node];
    }

    const values = tree.value[node];
    const sum = values[0] + values[1];
    return sum > 0 ? values[posIdx] / sum : 0.5;
}

// ExtraTreesClassifier: 500 棵树概率平均
function extraTreesProbability(features) {
    if (features.length !== model.n_features) {
        throw new Error("Feature dimension mismatch");
    }

    const posIdx = model.classes.indexOf(1);
    let total = 0;
    for (const tree of model.forest) {
        total += treePositiveProbability(tree, features, posIdx);
    }
    return total / model.forest.length;
}

function renderChart(pNeg, pPos, threshold) {
    const chart = document.getElementById("chart");
    chart.hidden = false;
    chart.innerHTML = `
        <div class="bar-row">
            <span class="bar-label">Negative</span>
            <div class="bar-track">
                <div class="bar neg" style="width:${pNeg * 100}%"></div>
            </div>
            <span class="bar-value">${(pNeg * 100).toFixed(1)}%</span>
        </div>
        <div class="bar-row">
            <span class="bar-label">Positive (ADR)</span>
            <div class="bar-track">
                <div class="bar pos" style="width:${pPos * 100}%"></div>
                <div class="threshold-line" style="left:${threshold * 100}%"></div>
            </div>
            <span class="bar-value">${(pPos * 100).toFixed(1)}%</span>
        </div>
        <div class="threshold-note">
            Decision threshold: ${threshold}
            (positive if the bar reaches the line)
        </div>
    `;
}

// 主预测函数
function predict() {
    try {
        if (!RDKit || !model) {
            throw new Error("Model is not ready");
        }

        const smiles = document.getElementById("smiles").value.trim();
        if (!smiles) {
            throw new Error("Please enter SMILES");
        }

        const features = smilesToFingerprint(smiles);
        const pPos = extraTreesProbability(features);
        const pNeg = 1 - pPos;
        const threshold = Number(model.threshold ?? 0.5);
        const label = pPos >= threshold
            ? "Positive (ADR risk)"
            : "Negative";

        document.getElementById("result").innerHTML =
            `<b>P(ADR-positive):</b> ${(pPos * 100).toFixed(2)}%<br>` +
            `<b>Prediction:</b> ${label} ` +
            `(threshold ${threshold})`;

        renderChart(pNeg, pPos, threshold);

        const mol = RDKit.get_mol(smiles);
        if (mol) {
            try {
                document.getElementById("structure").innerHTML =
                    mol.get_svg();
            } finally {
                mol.delete();
            }
        }

    } catch (error) {
        document.getElementById("result").innerText =
            "Prediction error: " + error.message;
        console.error(error);
    }
}

// 启动
initialize();
