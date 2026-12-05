# ASL to English Sign Language Detector

An SSD MobileNet V2 TensorFlow 2 object-detection project for recognizing six
American Sign Language gestures: `hello`, `yes`, `no`, `thanks`, `iloveyou`,
and `please`.

The repository includes a trained checkpoint, an exported TensorFlow SavedModel,
and a TensorFlow.js graph model. Sample Pascal VOC annotations and TFRecord
datasets are included for the six gesture classes.

## Project structure

```text
annotations/
  label_map.pbtxt
  train.record
  test.record
my_ssd_mobnet/
  pipeline.config
  ckpt-*
  export/saved_model/
  tfjsexport/
Signlangtranslator.ipynb
realtime_image_collection.ipynb
```

## Requirements

- Windows or Linux
- Python 3.9 (recommended)
- TensorFlow 2.7.0
- A webcam for real-time notebook demos
- CUDA only if you intentionally set up TensorFlow GPU support

Create an isolated environment from the project root:

```powershell
py -3.9 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

TensorFlow 2.7.0 and TensorFlow.js 3.13.0 are the versions used to produce the
checked-in model artifacts. Newer TensorFlow releases may require re-training or
re-exporting the model.

## Usage

### Run the local browser UI

The browser UI loads the checked-in TensorFlow.js model and uses the webcam
directly, so it does not require the TensorFlow/Python setup.

```powershell
cd "D:\New folder\sign lang\Sign Language Project Source Code\ASL_to_English-main"
npm start
```

Open `http://127.0.0.1:3000`, then select **Start camera**. Allow webcam access
when the browser asks. Keep the hand sign inside the camera frame and press
`Stop` or close the page to end the session.

### 1. Collect images

Open `realtime_image_collection.ipynb` and run it from Jupyter/VS Code. It
captures 15 images per configured gesture and stores them under:

```text
Tensorflow/workspace/images/collectedimages/<label>/
```

Press `q` in the OpenCV window to stop collection early.

### 2. Train or evaluate

Open `Signlangtranslator.ipynb`. The notebook:

1. creates the TensorFlow Object Detection API directory layout;
2. downloads the SSD MobileNet V2 pretrained model;
3. generates TFRecord files;
4. updates the transfer-learning pipeline configuration;
5. trains and evaluates the detector;
6. exports SavedModel, TensorFlow.js, and optional TFLite artifacts;
7. runs image and webcam detection.

Run cells sequentially. The notebook creates a local `Tensorflow/` directory,
so the included exported model and checkpoint files remain usable without
re-training.

## Dataset format

Training and test images use Pascal VOC XML annotation files. The label map
contains exactly the six labels used by the training data. Keep label IDs
stable when changing the dataset; the TFRecord generator and `pipeline.config`
must reference the same label map.

## TensorFlow.js model

The browser-ready graph model is in `my_ssd_mobnet/tfjsexport/`. In a web
application, load `model.json` and pass the output tensor dimensions expected
by a TensorFlow.js Object Detection postprocessing implementation.

## Notes

- Training configuration values and local paths can differ from the included
  exports. Review `my_ssd_mobnet/pipeline.config` before a new training run.
- The included sample dataset is small and should not be treated as a
  production sign-language benchmark.
- Avoid committing new virtual environments, downloaded TensorFlow sources,
  temporary exports, or notebook cache files.
