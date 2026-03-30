async function predict() {

    const age = document.getElementById("age").value;
    const hba1c = document.getElementById("hba1c").value;
    const fasting = document.getElementById("fasting").value;
    const pp = document.getElementById("pp").value;
    const ncv = document.getElementById("ncv").value;
    const file = document.getElementById("file").files[0];

    // VALIDATION
    if (!age || !hba1c || !fasting || !pp || !ncv || !file) {
        alert("Please fill all fields and upload EMG file");
        return;
    }

    let formData = new FormData();
    formData.append("age", age);
    formData.append("hba1c", hba1c);
    formData.append("fasting", fasting);
    formData.append("pp", pp);
    formData.append("ncv", ncv);
    formData.append("file", file);

    const res = await fetch("http://127.0.0.1:5001/predict", {
        method: "POST",
        body: formData
    });

    const data = await res.json();

    document.getElementById("result").innerText =
    data.result + " (" + data.confidence + "% confidence)";
}