const browseBtn = document.getElementById("browseBtn");

const fileInput = document.getElementById("fileInput");

const previewImage = document.getElementById("previewImage");

const defaultPreview = document.getElementById("defaultPreview");

const detectBtn = document.getElementById("detectBtn");

const modelSelect = document.getElementById("modelSelect");

const resultBox = document.getElementById("resultBox");

const predictionText = document.getElementById("predictionText");

const fakeConfidence = document.getElementById("fakeConfidence");

const realConfidence = document.getElementById("realConfidence");

let selectedFile = null;

/* OPEN FILE PICKER */

browseBtn.addEventListener("click", () => {

    fileInput.click();
});

/* IMAGE PREVIEW */

fileInput.addEventListener("change", function () {

    const file = this.files[0];

    selectedFile = file;

    if (file) {

        const reader = new FileReader();

        reader.onload = function (event) {

            previewImage.src = event.target.result;

            previewImage.style.display = "block";

            defaultPreview.style.display = "none";
        };

        reader.readAsDataURL(file);
    }
});

/* DETECT BUTTON */

detectBtn.addEventListener("click", async () => {

    if (!selectedFile) {

        alert("Please upload image");

        return;
    }

    if (!modelSelect.value) {

        alert("Please select model");

        return;
    }

    const formData = new FormData();

    formData.append("image", selectedFile);

    formData.append("model", modelSelect.value);

    try {

        const response = await fetch(
            "http://127.0.0.1:5000/predict",
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        resultBox.style.display = "block";

        predictionText.innerText =
            "Prediction : " + data.prediction;

        fakeConfidence.innerText =
            "AI Confidence : " +
            data.fake_confidence.toFixed(2) + "%";

        realConfidence.innerText =
            "Real Confidence : " +
            data.real_confidence.toFixed(2) + "%";

    }

    catch (error) {

        console.log(error);

        alert("Backend connection error");
    }
});