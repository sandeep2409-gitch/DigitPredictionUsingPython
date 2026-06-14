/**
 * Handwriting Digit Recognition Console JS
 * Day 22 of 30 Days Challenge
 * Canvas drawing engine, undo/redo state manager, API endpoints sync.
 */

document.addEventListener('DOMContentLoaded', () => {
    // --- Elements ---
    const canvas = document.getElementById('drawing-canvas');
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    
    const brushSizeSlider = document.getElementById('brush-size');
    const brushSizeVal = document.getElementById('brush-size-val');
    
    const btnUndo = document.getElementById('btn-undo');
    const btnRedo = document.getElementById('btn-redo');
    const btnClear = document.getElementById('btn-clear');
    const btnPredict = document.getElementById('btn-predict');
    const btnRetrain = document.getElementById('btn-retrain');
    
    const autopredictToggle = document.getElementById('switch-autopredict');
    const predictionDigit = document.getElementById('prediction-digit');
    const predictionScore = document.getElementById('prediction-score');
    const predictionBox = document.querySelector('.prediction-box');
    
    const previewImage = document.getElementById('preview-image');
    const previewContainer = document.querySelector('.preview-img-container');
    const previewPlaceholder = document.getElementById('preview-placeholder');
    
    const modelStatusText = document.getElementById('model-status-text');
    const modelStatusIndicator = document.getElementById('status-indicator');
    const modelMessage = document.getElementById('model-message');
    const trainingProgressContainer = document.getElementById('training-progress-container');
    const trainingProgressBar = document.getElementById('training-progress-bar');
    const trainingEpoch = document.getElementById('training-epoch');
    const trainingAccuracy = document.getElementById('training-accuracy');

    // --- State Variables ---
    let isDrawing = false;
    let lastX = 0;
    let lastY = 0;
    let strokeCount = 0;
    
    // Undo / Redo History Stacks
    let undoStack = [];
    let redoStack = [];
    const MAX_HISTORY = 20;

    // Polling Intervals
    let statusPollInterval = null;
    let currentModelStatus = 'idle';

    // Debounce predict
    let predictDebounceTimer = null;

    // --- Initial Setup ---
    setupCanvas();
    saveCanvasState(); // Save empty state as index 0
    startModelStatusPolling();
    updateButtonStates();

    // --- Canvas Configuration ---
    function setupCanvas() {
        // Set canvas line properties
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.strokeStyle = '#ffffff'; // Draw with white strokes on transparent/black
        ctx.lineWidth = brushSizeSlider.value;

        // Mouse Events
        canvas.addEventListener('mousedown', startDrawing);
        canvas.addEventListener('mousemove', draw);
        canvas.addEventListener('mouseup', stopDrawing);
        canvas.addEventListener('mouseleave', stopDrawing);

        // Touch Events (Mobile Support)
        canvas.addEventListener('touchstart', (e) => {
            e.preventDefault();
            const touch = e.touches[0];
            const mouseEvent = new MouseEvent('mousedown', {
                clientX: touch.clientX,
                clientY: touch.clientY
            });
            canvas.dispatchEvent(mouseEvent);
        }, { passive: false });

        canvas.addEventListener('touchmove', (e) => {
            e.preventDefault();
            const touch = e.touches[0];
            const mouseEvent = new MouseEvent('mousemove', {
                clientX: touch.clientX,
                clientY: touch.clientY
            });
            canvas.dispatchEvent(mouseEvent);
        }, { passive: false });

        canvas.addEventListener('touchend', (e) => {
            e.preventDefault();
            const mouseEvent = new MouseEvent('mouseup', {});
            canvas.dispatchEvent(mouseEvent);
        }, { passive: false });
    }

    // --- Drawing Functions ---
    function startDrawing(e) {
        if (currentModelStatus === 'training' || currentModelStatus === 'loading') {
            return; // Block drawing if CNN is not ready
        }
        isDrawing = true;
        
        // Get correct coordinate offset
        const rect = canvas.getBoundingClientRect();
        
        // Compute correct scale ratio if canvas is styled differently than width/height attributes
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;

        lastX = (e.clientX - rect.left) * scaleX;
        lastY = (e.clientY - rect.top) * scaleY;
        
        // Draw a single dot on click
        ctx.beginPath();
        ctx.arc(lastX, lastY, ctx.lineWidth / 2, 0, Math.PI * 2);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.fill();
        ctx.closePath();
        
        // Reset redo stack when new drawing starts
        redoStack = [];
    }

    function draw(e) {
        if (!isDrawing) return;

        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;

        const x = (e.clientX - rect.left) * scaleX;
        const y = (e.clientY - rect.top) * scaleY;

        ctx.beginPath();
        ctx.moveTo(lastX, lastY);
        ctx.lineTo(x, y);
        ctx.stroke();
        ctx.closePath();

        lastX = x;
        lastY = y;
        strokeCount++;

        // Real-time prediction (debounced)
        if (autopredictToggle.checked) {
            debouncePredict();
        }
    }

    function stopDrawing() {
        if (!isDrawing) return;
        isDrawing = false;
        
        // Save canvas history
        saveCanvasState();
        updateButtonStates();

        // Perform instant prediction on stroke complete
        if (autopredictToggle.checked) {
            if (predictDebounceTimer) clearTimeout(predictDebounceTimer);
            runPrediction();
        }
    }

    // --- History Managers (Undo/Redo) ---
    function saveCanvasState() {
        // Limit stack size
        if (undoStack.length >= MAX_HISTORY) {
            undoStack.shift();
        }
        undoStack.push(canvas.toDataURL());
    }

    function undo() {
        if (undoStack.length <= 1) return; // Need at least empty state

        // Pop current state and push to redo stack
        const currentState = undoStack.pop();
        redoStack.push(currentState);

        // Load previous state
        const previousState = undoStack[undoStack.length - 1];
        loadCanvasFromDataURL(previousState, () => {
            updateButtonStates();
            if (isCanvasEmpty()) {
                clearPredictionUI();
            } else if (autopredictToggle.checked) {
                runPrediction();
            }
        });
    }

    function redo() {
        if (redoStack.length === 0) return;

        const nextState = redoStack.pop();
        undoStack.push(nextState);

        loadCanvasFromDataURL(nextState, () => {
            updateButtonStates();
            if (autopredictToggle.checked) {
                runPrediction();
            }
        });
    }

    function loadCanvasFromDataURL(dataURL, callback) {
        const img = new Image();
        img.onload = () => {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, 0, 0);
            if (callback) callback();
        };
        img.src = dataURL;
    }

    function clearCanvas() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        // Reset history stacks with empty canvas
        undoStack = [];
        redoStack = [];
        saveCanvasState();
        
        updateButtonStates();
        clearPredictionUI();
    }

    function isCanvasEmpty() {
        const buffer = ctx.getImageData(0, 0, canvas.width, canvas.height);
        // Check if any non-transparent pixels exist
        for (let i = 3; i < buffer.data.length; i += 4) {
            if (buffer.data[i] > 10) return false;
        }
        return true;
    }

    function updateButtonStates() {
        btnUndo.disabled = undoStack.length <= 1;
        btnRedo.disabled = redoStack.length === 0;
    }

    // --- UI Controls Event Listeners ---
    brushSizeSlider.addEventListener('input', () => {
        const val = brushSizeSlider.value;
        ctx.lineWidth = val;
        brushSizeVal.textContent = `${val}px`;
    });

    btnClear.addEventListener('click', clearCanvas);
    btnUndo.addEventListener('click', undo);
    btnRedo.addEventListener('click', redo);

    autopredictToggle.addEventListener('change', () => {
        if (autopredictToggle.checked) {
            btnPredict.style.display = 'none';
            if (!isCanvasEmpty()) runPrediction();
        } else {
            btnPredict.style.display = 'flex';
        }
    });

    btnPredict.addEventListener('click', runPrediction);

    if (btnRetrain) {
        btnRetrain.addEventListener('click', () => {
            if (confirm("Are you sure you want to force retrain the CNN? This will delete the saved model file and rebuild it on the MNIST training dataset.")) {
                triggerRetraining();
            }
        });
    }

    // --- ML Inference Sync API ---
    function debouncePredict() {
        if (predictDebounceTimer) clearTimeout(predictDebounceTimer);
        predictDebounceTimer = setTimeout(() => {
            runPrediction();
        }, 300); // 300ms debounce
    }

    function runPrediction() {
        if (isCanvasEmpty()) {
            clearPredictionUI();
            return;
        }

        predictionBox.classList.add('scanning');

        const imageBase64 = canvas.toDataURL('image/png');
        
        fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: imageBase64 })
        })
        .then(response => {
            if (!response.ok) {
                throw new Error("HTTP error " + response.status);
            }
            return response.json();
        })
        .then(data => {
            predictionBox.classList.remove('scanning');
            if (data.success) {
                displayPredictions(data);
            } else {
                console.error("Prediction failed:", data.error);
            }
        })
        .catch(err => {
            predictionBox.classList.remove('scanning');
            console.error("API Error during prediction:", err);
        });
    }

    function displayPredictions(data) {
        // 1. Show final output
        predictionDigit.textContent = data.predicted_digit;
        predictionScore.textContent = `${(data.confidence * 100).toFixed(1)}%`;
        predictionBox.classList.add('has-prediction');

        // 2. Render centered 28x28 ML image preview
        previewImage.src = data.preview_image;
        previewContainer.classList.add('has-image');
        
        // 3. Render confidences chart distribution
        const probabilities = data.probabilities;
        const highestVal = Math.max(...probabilities);
        const highestIdx = probabilities.indexOf(highestVal);

        document.querySelectorAll('.prob-row').forEach(row => {
            const digit = parseInt(row.getAttribute('data-digit'));
            const prob = probabilities[digit];
            
            const barFill = row.querySelector('.bar-fill');
            const percentLabel = row.querySelector('.percentage-label');
            
            // Set widths and text
            if (barFill) barFill.style.width = `${(prob * 100).toFixed(1)}%`;
            if (percentLabel) percentLabel.textContent = `${(prob * 100).toFixed(1)}%`;

            // Highlight highest probability digit
            if (digit === highestIdx && prob > 0.01) {
                row.classList.add('highest');
            } else {
                row.classList.remove('highest');
            }
        });
    }

    function clearPredictionUI() {
        predictionDigit.textContent = '-';
        predictionScore.textContent = '-';
        predictionBox.classList.remove('has-prediction');
        
        previewImage.src = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
        previewContainer.classList.remove('has-image');

        document.querySelectorAll('.prob-row').forEach(row => {
            row.classList.remove('highest');
            const barFill = row.querySelector('.bar-fill');
            const percentLabel = row.querySelector('.percentage-label');
            if (barFill) barFill.style.width = '0%';
            if (percentLabel) percentLabel.textContent = '0.0%';
        });
    }

    // --- Model Training Status Polling ---
    function startModelStatusPolling() {
        checkModelStatus(); // run immediately
        // Poll status every 1.5 seconds while training/loading, or every 5 seconds once ready
        statusPollInterval = setInterval(checkModelStatus, 1500);
    }

    function checkModelStatus() {
        fetch('/model-status')
        .then(response => response.json())
        .then(data => {
            updateModelStatusUI(data);
        })
        .catch(err => {
            console.error("Error checking model status:", err);
            if (modelStatusText) {
                modelStatusText.textContent = "Offline";
                modelStatusText.className = "status-text text-red";
            }
            if (modelStatusIndicator) {
                modelStatusIndicator.className = "status-indicator-dot dot-red";
            }
            if (modelMessage) {
                modelMessage.textContent = "Failed to connect to Python backend server.";
            }
        });
    }

    function updateModelStatusUI(data) {
        currentModelStatus = data.status;
        
        // Handle transitions in polling frequency
        if (data.status === 'ready' && statusPollInterval) {
            // Slow down polling when model is fully ready and static
            clearInterval(statusPollInterval);
            statusPollInterval = setInterval(checkModelStatus, 6000);
        } else if ((data.status === 'training' || data.status === 'loading') && statusPollInterval) {
            // Fast polling during state changes
            clearInterval(statusPollInterval);
            statusPollInterval = setInterval(checkModelStatus, 1000);
        }

        // Apply CSS and Info based on status state
        if (data.status === 'ready') {
            if (modelStatusText) {
                modelStatusText.textContent = "Ready";
                modelStatusText.className = "status-text text-green";
            }
            if (modelStatusIndicator) {
                modelStatusIndicator.className = "status-indicator-dot dot-green";
            }
            if (trainingProgressContainer) {
                trainingProgressContainer.classList.add('hidden');
            }
            if (btnRetrain) {
                btnRetrain.disabled = false;
            }
            
            // Build CNN parameter report summary
            if (modelMessage) {
                modelMessage.innerHTML = `
                    <div class="model-meta">
                        <strong>CNN Architecture:</strong> Conv2D (32 filters) &rarr; MaxPooling &rarr; Conv2D (64 filters) &rarr; MaxPooling &rarr; Dense (128 units) &rarr; Softmax (10).<br>
                        <span class="font-sm text-secondary">Accurately filters spatial features, crops bounding boundaries, and scales digits for precise inference.</span>
                    </div>
                `;
            }
        } 
        else if (data.status === 'training') {
            if (modelStatusText) {
                modelStatusText.textContent = "Training Model";
                modelStatusText.className = "status-text text-orange";
            }
            if (modelStatusIndicator) {
                modelStatusIndicator.className = "status-indicator-dot dot-orange";
            }
            if (btnRetrain) {
                btnRetrain.disabled = true;
            }
            
            // Display active progress info
            if (trainingProgressContainer) {
                trainingProgressContainer.classList.remove('hidden');
            }
            const progress = data.progress;
            
            if (trainingEpoch) {
                trainingEpoch.textContent = `Epoch ${progress.epoch}/${progress.total_epochs}`;
            }
            if (trainingAccuracy) {
                trainingAccuracy.textContent = `Acc: ${(progress.accuracy * 100).toFixed(1)}%`;
            }
            
            // Progress percentage
            const pct = (progress.epoch / progress.total_epochs) * 100;
            if (trainingProgressBar) {
                trainingProgressBar.style.width = `${pct}%`;
            }
            
            if (modelMessage) {
                modelMessage.innerHTML = `
                    <div class="model-training-info font-sm text-secondary">
                        Downloading MNIST datasets & fitting weights...<br>
                        <strong>Val Loss:</strong> ${progress.val_loss.toFixed(4)} | <strong>Val Acc:</strong> ${(progress.val_accuracy * 100).toFixed(1)}%
                    </div>
                `;
            }
        } 
        else if (data.status === 'loading') {
            if (modelStatusText) {
                modelStatusText.textContent = "Loading Model";
                modelStatusText.className = "status-text text-orange";
            }
            if (modelStatusIndicator) {
                modelStatusIndicator.className = "status-indicator-dot dot-orange";
            }
            if (btnRetrain) {
                btnRetrain.disabled = true;
            }
            if (trainingProgressContainer) {
                trainingProgressContainer.classList.add('hidden');
            }
            if (modelMessage) {
                modelMessage.textContent = data.progress.message || "Reading saved keras file from disk...";
            }
        } 
        else if (data.status === 'error') {
            if (modelStatusText) {
                modelStatusText.textContent = "Error";
                modelStatusText.className = "status-text text-red";
            }
            if (modelStatusIndicator) {
                modelStatusIndicator.className = "status-indicator-dot dot-red";
            }
            if (btnRetrain) {
                btnRetrain.disabled = false;
            }
            if (trainingProgressContainer) {
                trainingProgressContainer.classList.add('hidden');
            }
            if (modelMessage) {
                modelMessage.innerHTML = `<span class="text-red">Training failed: ${data.error}</span>`;
            }
        }
    }

    function triggerRetraining() {
        fetch('/retrain', {
            method: 'POST'
        })
        .then(response => response.json())
        .then(data => {
            if (data.status === 'success') {
                // Instantly swap status and fast poll
                currentModelStatus = 'training';
                checkModelStatus();
                if (statusPollInterval) clearInterval(statusPollInterval);
                statusPollInterval = setInterval(checkModelStatus, 1000);
            }
        })
        .catch(err => console.error("Error triggering retraining:", err));
    }
});
