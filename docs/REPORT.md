# Traffic Sign Classification Using a Lightweight CNN with Data Augmentation

## 1 Introduction

Traffic sign recognition is an important component of autonomous driving and
driver-assistance systems. Images captured in real environments vary because of
illumination, viewing angle, scale, and motion. This project develops a compact
convolutional neural network for classification on the German Traffic Sign
Recognition Benchmark (GTSRB). The objective is to retain a small computational
footprint while achieving reliable performance through appropriate
preprocessing, training-only data augmentation, and careful evaluation.

The pipeline includes dataset loading, preprocessing, augmentation, model
training, validation, checkpoint selection, and evaluation on the official
independent test set. Five included checkpoints achieve a mean test accuracy of
95.22% on 12,630 official test images. This value is the mean of five separate
checkpoint evaluations and is not an ensemble prediction result.

## 2 Methods

### 2.1 Model Architecture

The CNN contains three convolutional blocks. Each block uses a 3 x 3
convolution with bias disabled, batch normalization, ReLU activation, and 2 x 2
max pooling. Channel counts increase from 16 to 32 and 64 while spatial
resolution decreases from 48 x 48 to 6 x 6. Global average pooling converts the
final feature map into 64 values. Two fully connected layers with dropout output
43 class logits.

| Stage | Output shape |
|---|---|
| RGB input | 3 x 48 x 48 |
| Block 1 | 16 x 24 x 24 |
| Block 2 | 32 x 12 x 12 |
| Block 3 | 64 x 6 x 6 |
| Global average pooling | 64 x 1 x 1 |
| Classifier | 43 logits |

The model contains 37,563 trainable parameters. Convolutional biases are omitted
because the following batch-normalization layers already include learnable
offsets.

### 2.2 Data Augmentation and Preprocessing

Brightness and contrast jitter with strength 0.4 are applied only to training
images. Training, validation, and test images are resized to 48 x 48 and
converted with `ToTensor`, mapping 8-bit pixels into the [0, 1] interval.

| Split | Processing |
|---|---|
| Training | Brightness/contrast jitter, resize, ToTensor |
| Validation | Resize, ToTensor |
| Test | Resize, ToTensor |

No input Normalize transform is used for the included checkpoints. An earlier
test pipeline applied `Normalize(0.5, 0.5)` only to test images, changing their
range to [-1, 1] despite training on [0, 1]. Removing the test-only operation
restored preprocessing consistency. If normalization is introduced in future
work, the same statistics must be used for all splits and the model retrained.

### 2.3 Training and Validation Strategy

Training uses AdamW, cross-entropy loss, a learning rate of 0.002, weight decay
of 0.0001, a default batch size of 64, and 25 epochs per fold. Dropout with
probability 0.3 reduces reliance on individual features. The best checkpoint is
saved whenever validation accuracy improves.

GTSRB training filenames identify a track and frame. Frames with the same class
and track originate from one physical sign. The current public code therefore
uses `StratifiedGroupKFold`, keeping a physical-sign track entirely in training
or validation within each fold. This avoids the optimistic validation estimate
caused by placing neighboring frames of one sign on both sides.

## 3 Experimental Setup

The local dataset contains 39,209 official training images and 12,630 official
test images from 43 classes. Testing is performed with `model.eval()` and
`torch.inference_mode()`. Metrics include Top-1 accuracy, dynamically computed
per-class accuracy, and standard deviation across the five independently
evaluated checkpoints.

The included pretrained checkpoints were created by an earlier image-level
fold workflow. Because that validation split allowed track overlap, its old
cross-validation score is intentionally omitted. New validation results should
be generated with the current group-aware training pipeline.

## 4 Results and Discussion

### 4.1 Independent Test Results

| Checkpoint | Accuracy |
|---|---:|
| Checkpoint 01 | 96.37% |
| Checkpoint 02 | 94.45% |
| Checkpoint 03 | 94.67% |
| Checkpoint 04 | 95.51% |
| Checkpoint 05 | 95.11% |
| Mean | 95.22% |
| Standard deviation | 0.68 percentage points |

The spread across checkpoints is small, although the independent test accuracy
is lower than the previously observed image-level validation result. This is
expected because the official test set is genuinely independent, whereas
neighboring frames in the former validation scheme were highly similar.

### 4.2 Preprocessing Consistency

With the test-only Normalize operation, the same checkpoints averaged about
76% under a controlled re-evaluation. With the test pipeline restored to the
same [0, 1] representation used during training, the mean reached 95.22%. This
comparison demonstrates that consistent preprocessing is essential: a trained
model expects the input distribution used when its parameters and
batch-normalization statistics were learned.

### 4.3 Limitations and Future Work

The network classifies cropped signs and does not perform detection. The
compact architecture is intended as a lightweight baseline. Further work could
train new checkpoints with the track-aware folds, add fixed robustness suites
for blur and weather, compare against MobileNet or ResNet-18, and evaluate a
clearly labeled checkpoint ensemble separately from single-model results.

## 5 Conclusion

This project presents a small CNN for 43-class traffic-sign classification.
Global average pooling limits the network to 37,563 parameters, while
brightness and contrast augmentation improve exposure to illumination changes.
After correcting the train/test preprocessing mismatch, five checkpoints
achieved a mean accuracy of 95.22% on the official independent test set. The
public training pipeline also replaces image-level folds with track-aware
grouped folds, improving the reliability of future validation experiments.

## References

1. J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel. The German Traffic Sign
   Recognition Benchmark: A multi-class classification competition. IJCNN,
   2011. DOI: 10.1109/IJCNN.2011.6033395.
2. S. Ioffe and C. Szegedy. Batch Normalization: Accelerating Deep Network
   Training by Reducing Internal Covariate Shift. ICML, 2015.
3. I. Loshchilov and F. Hutter. Decoupled Weight Decay Regularization. ICLR,
   2019.

