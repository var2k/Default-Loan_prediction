// script.js

document.getElementById("loanForm").onsubmit = async (e) => {
  e.preventDefault(); // Prevent the form from reloading the page
  const formData = new FormData(e.target);

  try {
    const res = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    const result = await res.json(); // Parse JSON response
    const resultEl = document.getElementById("result"); // Result display element

    if (result.error) {
      // If there's an error from the backend
      resultEl.className = "alert alert-danger";
      resultEl.innerText = "Error: " + result.error;
    } else {
      // Determine if loan was approved or rejected
      const isApproved = result.prediction.toLowerCase().includes("approved");
      const statusClass = isApproved ? "alert alert-success" : "alert alert-danger";

      resultEl.className = statusClass;
      resultEl.innerText = `🔍 Loan Status: ${result.prediction} — Risk Score: ${result.probability}`;
    }

    resultEl.classList.remove("d-none");
  } catch (error) {
    console.error("Prediction error:", error);
    alert("❌ Prediction request failed. Please try again.");
  }
};
