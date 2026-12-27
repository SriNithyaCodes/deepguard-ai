# Model Integration

Place a trained image deepfake classifier at `model/deepfake_model.pth` or `model/deepfake_model.h5`.

The current API intentionally runs in labeled DEMO mode until a trained model is configured. Demo classification uses deterministic image texture and edge-statistics; it is not a validated forensic result.

Supported integration: PyTorch or TensorFlow model loading, with Grad-CAM only when a valid convolutional model and target layer are available.