
// ==========================================
// BACKEND CONFIGURATION
// ==========================================

// Replace this with the inference backend URL
// after the backend has been deployed.

const API_BASE_URL = "https://features-created-coat-opened.trycloudflare.com";

const BATCH_SIZE = 8;

const $ = (id) => document.getElementById(id);

let backendConnected = false;
let uploadedRows = [];
let predictions = [];
let singleBusy = false;
let batchBusy = false;
let fileVersion = 0;

const validLabels = ["Favour", "Against", "None"];

const descriptions = {
    Favour: "The comment supports the target climate change claim.",
    Against: "The comment disagrees with the target climate change claim.",
    None: "The comment does not express a clear stance towards the claim."
};


// ==========================================
// BACKEND CONNECTION
// ==========================================

async function checkBackend() {

    backendConnected = false;

    if (!API_BASE_URL) {
        $("backendStatus").textContent =
            "⚪ Model backend not connected";

        $("backendStatus").classList.remove("connected");

        updateButtons();
        return;
    }

    try {

        const response = await fetch(
            `${API_BASE_URL}/health`,
            { signal: AbortSignal.timeout(10000) }
        );

        if (!response.ok) {
            throw new Error("Backend unavailable");
        }

        const data = await response.json();

        backendConnected = data.status === "ready";

    } catch (error) {

        backendConnected = false;

    }

    $("backendStatus").textContent = backendConnected
        ? "🟢 Model backend connected"
        : "🔴 Model backend unavailable";

    $("backendStatus").classList.toggle(
        "connected", backendConnected
    );

    updateButtons();
}


function updateButtons() {

    $("predictBtn").disabled =
        !backendConnected ||
        !($("comment").value.trim()) ||
        singleBusy ||
        batchBusy;

    $("batchPredictBtn").disabled =
        !backendConnected ||
        uploadedRows.length === 0 ||
        batchBusy ||
        singleBusy;

    $("clearBtn").disabled = singleBusy;
    $("comment").disabled = singleBusy;
    $("language").disabled = singleBusy;

    document.querySelectorAll(".example-btn").forEach(button => {
        button.disabled = singleBusy;
    });

    $("chooseFileBtn").disabled = batchBusy;
    $("csvFile").disabled = batchBusy;
    $("resetBatchBtn").disabled = batchBusy;

    $("downloadBtn").disabled =
        batchBusy ||
        predictions.length === 0 ||
        predictions.length !== uploadedRows.length;
}


// ==========================================
// PREDICTION MODE SWITCHING
// ==========================================

function switchMode(mode) {

    const single = mode === "single";

    $("singlePanel").hidden = !single;
    $("batchPanel").hidden = single;

    $("singleTab").classList.toggle("active", single);
    $("batchTab").classList.toggle("active", !single);

    $("singleTab").setAttribute("aria-pressed", single);
    $("batchTab").setAttribute("aria-pressed", !single);
}

$("singleTab").addEventListener("click", () => {
    switchMode("single");
});

$("batchTab").addEventListener("click", () => {
    switchMode("batch");
});


// ==========================================
// SINGLE COMMENT PREDICTION
// ==========================================

$("comment").addEventListener("input", () => {

    $("charCount").textContent = $("comment").value.length;

    resetSingleResult();
    updateButtons();

});


function resetSingleResult() {

    $("predictionLabel").textContent = "Awaiting Prediction";
    $("predictionLabel").className = "prediction-label";

    $("predictionDescription").textContent =
        "Enter a comment to get started.";

    $("errorMessage").hidden = true;
}


$("clearBtn").addEventListener("click", () => {

    $("comment").value = "";
    $("charCount").textContent = "0";

    resetSingleResult();
    updateButtons();

});


document.querySelectorAll(".example-btn").forEach(button => {

    button.addEventListener("click", () => {

        $("language").value = button.dataset.language;
        $("comment").value = button.dataset.text;

        $("charCount").textContent = $("comment").value.length;

        resetSingleResult();
        updateButtons();

        $("comment").scrollIntoView({
            behavior: "smooth",
            block: "center"
        });

    });

});


async function apiRequest(endpoint, payload) {

    if (!API_BASE_URL) {
        throw new Error("The model backend is not configured.");
    }

    const response = await fetch(
        `${API_BASE_URL}${endpoint}`,
        {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload),
            signal: AbortSignal.timeout(180000)
        }
    );

    if (!response.ok) {
        throw new Error(`Prediction request failed (${response.status}).`);
    }

    return await response.json();
}


function validateLabel(label) {

    if (!validLabels.includes(label)) {
        throw new Error("The model returned an invalid stance label.");
    }

    return label;
}


$("predictBtn").addEventListener("click", async () => {

    const text = $("comment").value.trim();

    if (!text || singleBusy || batchBusy) return;

    singleBusy = true;

    resetSingleResult();

    $("loading").hidden = false;

    updateButtons();

    try {

        const data = await apiRequest("/predict", {
            text: text,
            language: $("language").value
        });

        const stance = validateLabel(data.predicted_stance);

        $("predictionLabel").textContent = stance;

        $("predictionLabel").className =
            `prediction-label ${stance.toLowerCase()}`;

        $("predictionDescription").textContent =
            descriptions[stance];

    } catch (error) {

        $("errorMessage").textContent = error.message;
        $("errorMessage").hidden = false;

    } finally {

        singleBusy = false;

        $("loading").hidden = true;

        updateButtons();

    }

});


// ==========================================
// CSV DOWNLOAD HELPER
// ==========================================

function downloadCSV(rows, filename, columns) {

    if (typeof Papa === "undefined") {
        throw new Error("CSV library could not be loaded.");
    }

    const csv = Papa.unparse(rows, {
        columns: columns,
        escapeFormulae: true
    });

    const blob = new Blob(
        ["\uFEFF", csv],
        { type: "text/csv;charset=utf-8;" }
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;
    link.download = filename;

    document.body.appendChild(link);

    link.click();
    link.remove();

    setTimeout(() => URL.revokeObjectURL(url), 1000);
}


// ==========================================
// SAMPLE CSV DOWNLOAD
// ==========================================

$("sampleBtn").addEventListener("click", () => {

    const sampleRows = [

        {
            id: "001",
            text: "जलवायु परिवर्तन एक गंभीर समस्या है।"
        },

        {
            id: "002",
            text: "ग्लोबल वार्मिंग कोई गंभीर समस्या नहीं है।"
        },

        {
            id: "003",
            text: "आज मौसम बहुत अच्छा है।"
        },

        {
            id: "004",
            text: "জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা।"
        },

        {
            id: "005",
            text: "বিশ্ব উষ্ণায়ন কোনো গুরুতর সমস্যা নয়।"
        }

    ];

    try {

        downloadCSV(
            sampleRows,
            "sample_climate_dataset.csv",
            ["id", "text"]
        );

    } catch (error) {

        showBatchError(error.message);

    }

});


// ==========================================
// CSV FILE UPLOAD
// ==========================================

$("chooseFileBtn").addEventListener("click", () => {

    if (!batchBusy) {
        $("csvFile").click();
    }

});


$("csvFile").addEventListener("change", event => {

    const file = event.target.files[0];

    if (file && !batchBusy) {
        processCSV(file);
    }

    event.target.value = "";

});


const dropZone = $("dropZone");

dropZone.addEventListener("dragover", event => {

    event.preventDefault();

    if (!batchBusy) {
        dropZone.classList.add("drag-over");
    }

});


dropZone.addEventListener("dragleave", () => {

    dropZone.classList.remove("drag-over");

});


dropZone.addEventListener("drop", event => {

    event.preventDefault();

    dropZone.classList.remove("drag-over");

    if (batchBusy) return;

    const file = event.dataTransfer.files[0];

    if (file) {
        processCSV(file);
    }

});


function showBatchError(message) {

    $("batchError").textContent = message;
    $("batchError").hidden = false;

}


function clearBatchResults() {

    predictions = [];

    $("batchResults").hidden = true;
    $("progressSection").hidden = true;
    $("batchError").hidden = true;

    $("outputBody").replaceChildren();

    $("favourCount").textContent = "0";
    $("againstCount").textContent = "0";
    $("noneCount").textContent = "0";

    updateProgress(0, 0);
    updateButtons();
}


function resetBatch() {

    fileVersion++;

    uploadedRows = [];

    $("csvFile").value = "";

    $("fileInfo").hidden = true;
    $("previewSection").hidden = true;

    $("previewBody").replaceChildren();

    clearBatchResults();
}


$("resetBatchBtn").addEventListener("click", () => {

    if (!batchBusy) {
        resetBatch();
    }

});


// ==========================================
// CSV VALIDATION AND PARSING
// ==========================================

function processCSV(file) {

    resetBatch();

    const currentVersion = fileVersion;

    if (!file.name.toLowerCase().endsWith(".csv")) {

        showBatchError("Please upload a valid .csv file.");
        return;

    }

    if (file.size > 10 * 1024 * 1024) {

        showBatchError("Please upload a CSV smaller than 10 MB.");
        return;

    }

    if (typeof Papa === "undefined") {

        showBatchError("CSV parser could not be loaded.");
        return;

    }

    Papa.parse(file, {

        header: true,

        skipEmptyLines: "greedy",

        dynamicTyping: false,

        encoding: "UTF-8",

        transformHeader: header =>
            header.replace(/^\uFEFF/, "").trim().toLowerCase(),

        complete: function(results) {

            if (currentVersion !== fileVersion) return;

            const columns = results.meta.fields || [];

            if (
                !columns.includes("id") ||
                !columns.includes("text")
            ) {

                showBatchError(
                    "CSV must contain the columns id and text."
                );

                return;
            }

            if (results.errors.length > 0) {

                showBatchError(
                    "CSV parsing error: " +
                    results.errors[0].message
                );

                return;
            }

            if (results.data.length === 0) {

                showBatchError("The CSV file contains no comments.");
                return;

            }

            const invalidRow = results.data.findIndex(row =>
                !String(row.id ?? "").trim() ||
                !String(row.text ?? "").trim()
            );

            if (invalidRow !== -1) {

                showBatchError(
                    `Missing ID or text in data row ${invalidRow + 1}.`
                );

                return;
            }

            uploadedRows = results.data.map(row => ({
                id: String(row.id),
                text: String(row.text)
            }));

            $("fileName").textContent = file.name;

            $("fileSize").textContent =
                `${(file.size / 1024).toFixed(2)} KB`;

            $("totalRows").textContent =
                uploadedRows.length.toLocaleString();

            $("validationStatus").textContent =
                "✓ CSV file validated successfully";

            $("fileInfo").hidden = false;
            $("previewSection").hidden = false;

            renderTable(
                $("previewBody"),
                uploadedRows.slice(0, 5),
                ["id", "text"]
            );

            updateButtons();

        },

        error: function(error) {

            if (currentVersion !== fileVersion) return;

            showBatchError(error.message);

        }

    });

}


// ==========================================
// SAFE TABLE RENDERING
// ==========================================

function renderTable(tbody, rows, columns) {

    tbody.replaceChildren();

    rows.forEach(row => {

        const tr = document.createElement("tr");

        columns.forEach(column => {

            const td = document.createElement("td");

            td.textContent = row[column] ?? "";

            tr.appendChild(td);

        });

        tbody.appendChild(tr);

    });

}


// ==========================================
// PROGRESS BAR
// ==========================================

function updateProgress(completed, total) {

    const percent = total
        ? Math.round((completed / total) * 100)
        : 0;

    $("progressBar").style.width = `${percent}%`;

    $("progressTrack").setAttribute(
        "aria-valuenow", percent
    );

    $("progressPercent").textContent = `${percent}%`;

    $("progressText").textContent =
        `${completed} of ${total} comments processed`;
}


// ==========================================
// BATCH PREDICTION
// ==========================================

$("batchPredictBtn").addEventListener("click", async () => {

    if (
        !uploadedRows.length ||
        !backendConnected ||
        batchBusy ||
        singleBusy
    ) return;

    clearBatchResults();

    batchBusy = true;

    $("progressSection").hidden = false;

    updateButtons();

    const total = uploadedRows.length;

    updateProgress(0, total);

    try {

        for (let i = 0; i < total; i += BATCH_SIZE) {

            const batch = uploadedRows.slice(
                i, i + BATCH_SIZE
            );

            $("batchStatus").textContent =
                `Processing comments ${i + 1}–${i + batch.length}...`;

            const data = await apiRequest("/predict_batch", {

                texts: batch.map(row => row.text)

            });

            if (
                !Array.isArray(data.predictions) ||
                data.predictions.length !== batch.length
            ) {

                throw new Error(
                    "Backend returned an incorrect number of predictions."
                );

            }

            const labels = data.predictions.map(validateLabel);

            batch.forEach((row, index) => {

                predictions.push({

                    id: row.id,

                    predicted_stance: labels[index]

                });

            });

            updateProgress(predictions.length, total);

        }

        $("batchStatus").textContent =
            "All comments processed successfully.";

        displayBatchResults();

    } catch (error) {

        showBatchError(
            `Prediction stopped after ${predictions.length} rows. ` +
            error.message
        );

        $("batchStatus").textContent =
            "Prediction incomplete. Please try again.";

    } finally {

        batchBusy = false;

        updateButtons();

    }

});


// ==========================================
// DISPLAY BATCH RESULTS
// ==========================================

function displayBatchResults() {

    const counts = {

        Favour: 0,

        Against: 0,

        None: 0

    };

    predictions.forEach(row => {

        counts[row.predicted_stance]++;

    });

    $("favourCount").textContent = counts.Favour;
    $("againstCount").textContent = counts.Against;
    $("noneCount").textContent = counts.None;

    $("completionMessage").textContent =
        `Successfully processed ${predictions.length} comments.`;

    renderTable(

        $("outputBody"),

        predictions.slice(0, 10),

        ["id", "predicted_stance"]

    );

    $("batchResults").hidden = false;

}


// ==========================================
// DOWNLOAD PREDICTED CSV
// ==========================================

$("downloadBtn").addEventListener("click", () => {

    if (
        batchBusy ||
        !predictions.length ||
        predictions.length !== uploadedRows.length
    ) return;

    try {

        downloadCSV(

            predictions,

            "stance_predictions.csv",

            ["id", "predicted_stance"]

        );

    } catch (error) {

        showBatchError(error.message);

    }

});


// ==========================================
// INITIALIZE APPLICATION
// ==========================================

switchMode("single");

updateButtons();

checkBackend();

setInterval(checkBackend, 30000);
