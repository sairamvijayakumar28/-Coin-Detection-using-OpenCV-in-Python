# WORKSHOP 04
# Coin Detection using Morphological Operations and Thresholding
## Name :  Sairam V
## Reg No :212225230237



## **Aim**
In this project, you will work with an image and apply morphological operations and thresholding techniques to detect and count the total number of coins present in the image.


## Software Required

1. Anaconda - Python 3.7
2. OpenCV (cv2)
3. NumPy
4. Matplotlib

## Algorithm:

### Step1:

Import the required libraries and read the coin image.

### Step2:

Convert the image to grayscale.

### Step3:

Split the image into its R, G and B channels and display them.

### Step4:

Apply binary inverse thresholding on the grayscale image.

### Step5:

Apply morphological operations (dilation using an elliptical structuring element) on the thresholded image.

### Step6:

Create a SimpleBlobDetector with area, circularity, convexity and inertia filters.

### Step7:

Detect the blobs (coins) using the detector and print the number of coins detected.

## Program:

```python
import cv2
import matplotlib.pyplot as plt
import numpy as np
```

### Step 1: Read Image

```python
# Read image
# Store it in the variable image
image = cv2.imread('coin.jpeg')
```

```python
# Dont Change the Code 
imageCopy = image.copy()
plt.imshow(image[:,:,::-1]);
plt.title("Original Image")
plt.show()
# Expected output
```

**Output:**

<img width="397" height="434" alt="image" src="https://github.com/user-attachments/assets/cf44d8de-9deb-478b-b993-b23720531592" />

### Step 2: Convert Image to Grayscale

```python
# Convert image to grayscale
# Store it in the variable imageGray
imageGray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
```

```python
plt.figure(figsize=(12,12))
plt.subplot(121);plt.imshow(image[:,:,::-1]);plt.title("Original Image")
plt.subplot(122); plt.imshow(imageGray,cmap='gray');plt.title("Grayscale Image"); plt.show()
# Expected output
```

**Output:**

<img width="986" height="522" alt="image" src="https://github.com/user-attachments/assets/239bafa7-32da-4d2d-a3f6-8020bc6bceb6" />

### Step 3: Split Image into R,G,B Channels

```python
# Split cell into channels
# Store them in variables imageB, imageG, imageR
imageRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# Split into RGB channels
imageR, imageG, imageB = cv2.split(imageRGB)
```

```python
plt.figure(figsize=(20,12))
plt.subplot(141);plt.imshow(image[:,:,::-1]);plt.title("Original Image")
plt.subplot(142);plt.imshow(imageB,cmap='gray');plt.title("Blue Channel")
plt.subplot(143);plt.imshow(imageG,cmap='gray');plt.title("Green Channel")
plt.subplot(144);plt.imshow(imageR,cmap='gray');plt.title("Red Channel");
plt.show()
# Expected output
```

**Output:**

<img width="1606" height="429" alt="image" src="https://github.com/user-attachments/assets/40a77aaa-d075-481a-a9b2-adf4ddac0b5f" />

### Step 4: Perform Thresholding

You will have to carry out this step with different threshold values to see which one suits you the most. Do not remove those intermediate images and make sure to document your findings.

```python
threshold_value = 50
# Binary inverse threshold
_, thresh = cv2.threshold(imageGray,threshold_value,255,cv2.THRESH_BINARY_INV)
```

```python
# Display the thresholded image
plt.figure(figsize=(8, 7))
plt.imshow(thresh, cmap='gray')
plt.title("Threshold Binary Inverse")
plt.axis("on")
plt.show()
# Expected output
```

**Output:**

<img width="554" height="603" alt="image" src="https://github.com/user-attachments/assets/0ae11001-f6c1-4a01-83a9-5e03c80250d0" />

### Step 5: Perform morphological operations

You will have to carry out this step with different kernel size, kernel shape and morphological operations to see which one (or more) suits you the most. Do not remove those intermediate images and make sure to document your findings.

```python
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5, 5))
```

```python
threshold_value = 40
_, thresh1 = cv2.threshold(imageGray,threshold_value,255,cv2.THRESH_BINARY_INV)
dilated = cv2.dilate(thresh1,kernel,iterations=2)
```

```python
plt.figure(figsize=(8, 7))
plt.imshow(dilated, cmap='gray')
plt.title("Dilated Image Iteration 2")
plt.axis("on")
plt.show()
```

**Output:**

<img width="554" height="603" alt="image" src="https://github.com/user-attachments/assets/3f3fb1dd-ef55-4aa7-bfdf-beecfd239a86" />

```python
plt.figure(figsize=(8, 7))
plt.imshow(dilated, cmap='gray')
plt.title("Eroded Image")
plt.axis("on")
plt.show()
```

**Output:**

<img width="554" height="603" alt="image" src="https://github.com/user-attachments/assets/56c0c178-5bcd-453a-8adc-2e9eab8cff3b" />

### Step 6: Create SimpleBlobDetector

```python
params = cv2.SimpleBlobDetector_Params()

params.filterByColor = True
params.blobColor = 0

params.minDistBetweenBlobs = 10

# Area
params.filterByArea = True
params.minArea = 500
params.maxArea = 50000

# Circularity
params.filterByCircularity = True
params.minCircularity = 0.5

# Convexity
params.filterByConvexity = True
params.minConvexity = 0.5

# Inertia
params.filterByInertia = True
params.minInertiaRatio = 0.5
```

```python
# Create SimpleBlobDetector
detector = cv2.SimpleBlobDetector_create(params)
```

### Step 7: Detect Coins


```python
# Detect blobs
keypoints = detector.detect(dilated)
```

```python
# Print number of coins detected
print("Number of coins detected:", len(keypoints))
```

**Output:**

<img width="1475" height="182" alt="image" src="https://github.com/user-attachments/assets/575a2f53-9834-484d-894d-1b79f418cf4a" />

## Result:
Thus, the coins in the image were successfully detected and counted using thresholding, morphological operations and the SimpleBlobDetector in Python and OpenCV. The number of coins detected is 9.
