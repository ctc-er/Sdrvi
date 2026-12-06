
let RDKit = null;
let model = null;

// 必须根据训练时的指纹参数修改
const FP_CONFIG = {
    radius: 2,
    fpSize: 2048,
    includeChirality: false,
    useBondTypes: true
};

// 初始化
async function initialize() {
    const result = document.getElementById("result");

    try {
        // 初始化 RDKit
        RDKit = await initRDKitModule();
        console.log("RDKit initialized successfully.");
        // 加载随机森林模型
        const response = await fetch("./model.json");

        if (!response.ok) {
            throw new Error("无法加载 model.json");
        }

        model = await response.json();

        if (model.n_features !== FP_CONFIG.fpSize) {
            throw new Error(
                `模型需要 ${model.n_features} 个特征，` +
                `但当前指纹配置为 ${FP_CONFIG.fpSize} 位`
            );
        }

        result.innerText =
            "Model loaded successfully. Ready to predict.";

    } catch (error) {
        result.innerText = "Initialization error: " + error.message;
        console.error(error);
    }
}



// SMILES -> Morgan Fingerprint

function smilesToFingerprint(smiles) {

    const mol = RDKit.get_mol(smiles);

    if (!mol) {
        throw new Error("Invalid SMILES");
    }

    try {

        // 1. Feature Morgan: 2048 bits
        const featMorganOptions = JSON.stringify({
            radius: 2,
            fplen: 2048,
            useFeatures: true
        });

        const featMorgan = mol.get_morgan_fp(
            featMorganOptions
        );

        // 2. MACCS: 167 bits
        const maccs = mol.get_maccs_fp();

        // 3. 转换成数值数组
        const featMorganArray = Array.from(
            featMorgan,
            x => Number(x)
        );

        const maccsArray = Array.from(
            maccs,
            x => Number(x)
        );

        // 4. 检查维度
        if (featMorganArray.length !== 2048) {
            throw new Error("FeatMorgan dimension mismatch");
        }

        if (maccsArray.length !== 167) {
            throw new Error("MACCS dimension mismatch");
        }

        // 5. 按训练时顺序拼接
        const features = [
            ...featMorganArray,
            ...maccsArray
        ];

        if (features.length !== 2215) {
            throw new Error("Total feature dimension mismatch");
        }

        return features;

    } finally {
        mol.delete();
    }
}

// 单棵决策树预测
function predictTree(tree, features) {

    let node = 0;

    while (tree.children_left[node] !== -1) {

        const featureIndex = tree.feature[node];
        const threshold = tree.threshold[node];

        if (features[featureIndex] <= threshold) {
            node = tree.children_left[node];
        } else {
            node = tree.children_right[node];
        }
    }

    return tree.value[node];
}

// 模型回归预测
function extraTreesPredict(features) {

    if (features.length !== model.n_features) {
        throw new Error("Feature dimension mismatch");
    }

    let total = 0;

    for (const tree of model.forest) {
        total += predictTree(tree, features);
    }

    return total / model.n_estimators;
}

// 主预测函数
function predict() {

    try {

        if (!RDKit || !model) {
            throw new Error("Model is not ready");
        }

        const smiles =
            document.getElementById("smiles").value.trim();

        if (!smiles) {
            throw new Error("Please enter SMILES");
        }

        // 1. 计算分子指纹
        const features = smilesToFingerprint(smiles);

        // 2. ExtraTrees 预测
        const prediction = extraTreesPredict(features);

        // 3. 展示结果
        document.getElementById("result").innerHTML =
            `<b>Predicted Value:</b><br>
             ${prediction.toFixed(6)}`;

        // 4. 展示分子结构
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
