document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const predictBtn = document.getElementById('predict-btn');
    const loader = document.getElementById('loader');
    const resultSection = document.getElementById('result-section');
    const predictionText = document.getElementById('prediction-text');
    const confidenceValue = document.getElementById('confidence-value');
    const confidenceFill = document.getElementById('confidence-fill');
    const resetBtn = document.getElementById('reset-btn');
    const loadMetricsBtn = document.getElementById('load-metrics-btn');
    const metricsDisplay = document.getElementById('metrics-display');

    const API_URL = 'http://127.0.0.1:5001';

    // Handle Drop Zone Clicking
    dropZone.addEventListener('click', () => fileInput.click());

    // Handle File Selection
    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            handleFile(file);
        }
    });

    // Handle Drag & Drop
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('drop-zone--over');
    });

    ['dragleave', 'dragend'].forEach(type => {
        dropZone.addEventListener(type, () => {
            dropZone.classList.remove('drop-zone--over');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            handleFile(e.dataTransfer.files[0]);
        }
        dropZone.classList.remove('drop-zone--over');
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please upload an image file.');
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            previewContainer.classList.remove('hidden');
            resultSection.classList.add('hidden');
            dropZone.classList.add('hidden');
        };
        reader.readAsDataURL(file);
    }

    // Handle Prediction
    predictBtn.addEventListener('click', async () => {
        const file = fileInput.files[0];
        if (!file) return;

        const formData = new FormData();
        formData.append('image', file);

        // UI State
        loader.classList.remove('hidden');
        predictBtn.disabled = true;

        try {
            const response = await fetch(`${API_URL}/predict`, {
                method: 'POST',
                body: formData
            });

            if (!response.ok) throw new Error('Prediction failed');

            const data = await response.ok ? await response.json() : { error: 'Server Error' };
            
            if (data.error) {
                alert(`Error: ${data.error}`);
            } else {
                displayResult(data);
            }
        } catch (error) {
            console.error(error);
            alert('Could not connect to the backend server. Make sure the API is running.');
        } finally {
            loader.classList.add('hidden');
            predictBtn.disabled = false;
        }
    });

    function displayResult(data) {
        resultSection.classList.remove('hidden');
        previewContainer.classList.add('hidden');
        
        predictionText.textContent = data.prediction;
        predictionText.className = `prediction-label prediction-${data.prediction}`;
        
        const confidencePct = (data.confidence * 100).toFixed(2);
        confidenceValue.textContent = `${confidencePct}%`;
        confidenceFill.style.width = `${confidencePct}%`;
        
        // Scroll to result
        resultSection.scrollIntoView({ behavior: 'smooth' });
    }

    // Handle Reset
    resetBtn.addEventListener('click', () => {
        fileInput.value = '';
        imagePreview.src = '';
        previewContainer.classList.add('hidden');
        resultSection.classList.add('hidden');
        dropZone.classList.remove('hidden');
    });

    // Handle Metrics
    loadMetricsBtn.addEventListener('click', async () => {
        try {
            const response = await fetch(`${API_URL}/metrics`);
            const data = await response.json();
            metricsDisplay.textContent = data.metrics;
            metricsDisplay.classList.remove('hidden');
            loadMetricsBtn.textContent = 'Refresh Metrics';
        } catch (error) {
            console.error(error);
            alert('Could not load metrics.');
        }
    });
});
