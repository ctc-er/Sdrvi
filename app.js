
let RDKit = null;
let model = null;
let composer = null;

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

    const ticks = [100, 80, 60, 40, 20, 0];
    const bars = [
        { label: "Negative", value: pNeg, cls: "neg" },
        { label: "Positive (ADR)", value: pPos, cls: "pos" }
    ];
    const grid = ticks.map(v =>
        `<div class="gridline" style="bottom:${v}%"></div>`
    ).join("");

    chart.innerHTML = `
        <div class="chart-title">Prediction Probability Distribution</div>
        <div class="chart-subtitle">
            Predicted probabilities for ADR outcome · threshold ${threshold}
        </div>
        <div class="y-axis-title">Probability (%)</div>
        <div class="vchart">
            <div class="y-axis">
                ${ticks.map(v => `<span>${v}</span>`).join("")}
            </div>
            <div class="plot">
                ${grid}
                <div class="bars">
                    ${bars.map(b => `
                        <div class="bar-col">
                            <div class="bar-value">${(b.value * 100).toFixed(1)}%</div>
                            <div class="bar ${b.cls}" style="height:${b.value * 100}%"></div>
                        </div>
                    `).join("")}
                </div>
            </div>
        </div>
        <div class="x-labels">
            ${bars.map(b => `<span>${b.label}</span>`).join("")}
        </div>
        <div class="threshold-note">
            Positive if probability ≥ ${threshold}. P=0 means the model found
            no positive-class evidence; it is not a calibrated zero risk.
        </div>
    `;
}

// ---------- Kekule.js structure editor ----------
function openDrawModal() {
    if (typeof Kekule === "undefined") {
        alert("Kekule.js 未加载，请检查 CDN 网络。");
        return;
    }

    const modal = document.getElementById("drawModal");
    modal.hidden = false;

    if (!composer) {
        composer = new Kekule.Editor.Composer(
            document.getElementById("kekule-editor")
        );
        composer.setDimension("100%", "420px");
    }

    const smiles = document.getElementById("smiles").value.trim();
    if (smiles) {
        // Kekule's SMILES reader may not be registered in the min bundle;
        // parse with RDKit.js and hand Kekule a MOL block instead.
        try {
            const rdMol = RDKit.get_mol(smiles);
            if (rdMol) {
                try {
                    const molblock = rdMol.get_molblock();
                    const kMol = Kekule.IO.loadFormatData(molblock, "mol");
                    if (kMol) composer.setChemObj(kMol);
                } finally {
                    rdMol.delete();
                }
            }
        } catch (e) {
            console.warn("Cannot load SMILES into editor:", e);
        }
    }

    // The modal is initially hidden; resize after it becomes visible.
    setTimeout(() => composer.setDimension("100%", "420px"), 50);
}

function closeDrawModal() {
    document.getElementById("drawModal").hidden = true;
}

function useDrawing() {
    try {
        if (!composer) {
            throw new Error("Editor is not ready");
        }
        const mols = composer.exportObjs(Kekule.Molecule);
        if (!mols || mols.length === 0) {
            throw new Error("Please draw a molecule first");
        }
        const smiles = Kekule.IO.saveFormatData(mols[0], "smi");
        if (!smiles) {
            throw new Error("Could not generate SMILES");
        }
        document.getElementById("smiles").value = smiles;
        closeDrawModal();
        predict();
    } catch (e) {
        alert("Draw error: " + e.message);
        console.error(e);
    }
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
            `<b>Prediction:</b> ${label} `   ;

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
