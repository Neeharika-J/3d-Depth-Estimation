# Two Clicks to Depth: Teaching My Phone to See in 3D
 
A first step towards understanding 3D computer vision using camera calibration, feature matching, and triangulation.
 
A photograph captures the world in two dimensions. We can identify objects, recognize their shapes, and locate them within an image, but determining how far away they are is a different problem.
 
A red box might occupy 200 pixels in an image, but those pixels alone don't tell us whether the box is 30 cm or 3 metres away.
 
Our eyes solve this problem naturally. Since each eye observes the world from a slightly different position, the brain uses the differences between the two views to perceive depth.
 
This project explores a similar idea using two photographs taken from slightly different positions with a smartphone. Using OpenCV, I experimented with camera calibration, feature matching, camera pose estimation, and triangulation to reconstruct 3D points and estimate the distance of a red box.
 
The goal wasn't to build a complete 3D reconstruction system. Instead, I wanted to understand the fundamental concepts behind stereo vision and how we can move from ordinary 2D images towards 3D scene understanding.
 
## The Aim: Taking the First Step Towards 3D Vision
 
One of the interesting things about computer vision is that a camera doesn't directly understand depth.
 
A conventional image provides pixel coordinates (x, y), but a 3D point requires an additional coordinate (z). Recovering that missing dimension is one of the fundamental challenges in 3D computer vision.
 
For this experiment, I wanted to explore three important concepts:
 
- Camera calibration: Understanding the camera's internal parameters, such as focal length and lens distortion.
- Camera movement estimation: Identifying how the camera moved between two photographs by finding corresponding points.
- Triangulation: Using the two camera viewpoints to estimate the 3D coordinates of those corresponding points.
 
Together, these steps allow us to estimate the depth of objects using multiple images.
 
This is closely related to the principles behind stereo vision, Structure from Motion (SfM), and Multi-View Stereo (MVS). These techniques are widely used in applications such as 3D reconstruction, robotics, autonomous navigation, augmented reality, and photogrammetry.
 
---
 
## Understanding the Basic Idea: Why Two Photos?
 
Imagine looking at an object and then moving your head slightly to the left.
 
The object appears to shift relative to the background. Nearby objects shift more noticeably, while distant objects appear to move less.
 
This phenomenon is called parallax.
 
![Two camera positions observing the same object, with rays intersecting at the object](two_view_triangulation.png)
 
When we capture two photographs from different positions, we can identify the same physical point in both images. The difference in its image coordinates provides information about its depth.
 
In a simplified stereo camera setup, where the cameras are aligned and move horizontally, depth can be estimated using:
 
**Z = (f × B) / d**
 
Where:
 
- Z = distance or depth of the point from the camera.
- f = focal length in pixels.
- B = baseline, or distance between the two camera positions.
- d = disparity, or horizontal pixel displacement of the corresponding point.
 
The relationship is intuitive: for a fixed camera baseline and focal length, nearby objects generally have greater disparity than distant objects.
 
However, my smartphone wasn't moved in a perfectly straight horizontal line. There was also some rotation between the photographs.
 
Therefore, instead of relying on the simplified disparity equation, I used camera pose estimation and triangulation to recover the 3D coordinates of matched points.
 
---
 
## Requirements
 
The experiment didn't require a stereo camera, depth sensor, or specialized hardware. I used an ordinary smartphone to capture the images.
 
Hardware:
 
- Smartphone camera.
- Printed chessboard calibration pattern.
- A red box of sweets (Indians would know!)as the object whose distance I wanted to estimate.
- A stable surface or setup to help capture images.
 
Software and libraries:
 
- Python
- OpenCV
- NumPy
- Matplotlib (for visualization, if required)
 
OpenCV provides implementations of the main operations needed for this experiment, including camera calibration, feature detection, essential matrix estimation, and triangulation.
 
---
 
## Experiment measurements
 
Distance between the two camera positions (baseline): approximately 20 cm.
 
Initial distance between the camera and the red box: approximately 60 cm.
 
---
 
## Setting Up the Experiment
 
Before implementing the pipeline, I needed to prepare two things: a calibrated camera and a pair of photographs with sufficient viewpoint variation.
 
### 1. Camera calibration using a chessboard
 
A camera introduces certain distortions when converting the real-world scene into an image. Its internal parameters also determine how 3D points are projected onto the image plane.
 
To estimate these parameters, I used a printed chessboard pattern.
 
The chessboard provides a set of easily identifiable corners whose positions can be described in a known coordinate system.
 
I captured 16 photographs of the chessboard from different positions and orientations. The pattern contained 9 × 6 inner corners.
 
First, I defined the corresponding 3D object points:
 
```python
objp = np.zeros((9 * 6, 3), np.float32)
 
objp[:, :2] = (
    np.mgrid[0:9, 0:6].T.reshape(-1, 2)
    * SQUARE_MM
)
```
 
Since the chessboard is flat, all its points lie on the same plane, so their Z coordinates are zero.
 
Next, I detected the chessboard corners in each image:
 
```python
ok, corners = cv2.findChessboardCornersSB(
    gray,
    (9, 6),
    cv2.CALIB_CB_EXHAUSTIVE |
    cv2.CALIB_CB_ACCURACY
)
```
 
Once the object points and corresponding image points were collected, I passed them to OpenCV's camera calibration function:
 
```python
err, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    size,
    None,
    None
)
```
 
This gave me two important outputs:
 
- Camera matrix (K): Contains the focal lengths in pixel units and the principal point, which represents the image centre.
- Distortion coefficients (dist): Describe the lens distortion that causes straight lines in the real world to appear slightly curved in an image.
 
I obtained a reprojection error of 2.73 pixels using the 16 calibration images.
 
Reprojection error measures how far the detected image points are from the corresponding points projected back into the image using the estimated camera parameters.
 
A lower error generally indicates a better calibration. An error below 1 pixel is often a useful target, although acceptable values depend on the camera, image resolution, and calibration setup.
 
My result suggested that there was still room to improve the calibration process.
 
### 2. Capturing the two photographs
 
After calibration, I captured two photographs of the scene containing the red box.
 
The important part was to ensure that both images contained overlapping views of the same scene.
 
I moved the phone slightly between the photographs, introducing a change in viewpoint.
 
For this experiment, I moved my smartphone approximately 20 cm to the right between the two photographs.
 
The initial distance between the camera and the red box was approximately 60 cm. Unfortunately, I didn't capture a separate photograph documenting this measurement, so I don't have visual proof of the original setup distance.
 
---
 
## Building the Depth Estimation Pipeline
 
With the calibration parameters and photographs ready, I could move on to the actual reconstruction process.
 
### Step 1: Removing lens distortion
 
Before matching points between the photographs, I corrected the lens distortion using the calibration parameters.
 
```python
img1 = cv2.undistort(img1, K, dist)
img2 = cv2.undistort(img2, K, dist)
```
 
This helps ensure that the subsequent geometric calculations operate on images with reduced lens distortion.
 
### Step 2: Finding corresponding points using SIFT
 
The next challenge was identifying the same physical points in both photographs.
 
For this, I used SIFT (Scale-Invariant Feature Transform).
 
SIFT detects distinctive features in an image and generates descriptors that can be used to identify those features across different viewpoints.
 
First, I converted both images to grayscale and extracted their keypoints and descriptors:
 
```python
g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
 
sift = cv2.SIFT_create(8000)
 
k1, d1 = sift.detectAndCompute(g1, None)
k2, d2 = sift.detectAndCompute(g2, None)
```
 
Next, I used a brute-force matcher to find the nearest descriptor matches:
 
```python
pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
```
 
Not every match is reliable. Some features may look similar even though they belong to different physical locations.
 
To reduce incorrect matches, I applied Lowe's ratio test:
 
```python
good = [
    m for m, n in pairs
    if m.distance < 0.75 * n.distance
]
 
p1 = np.float32([
    k1[m.queryIdx].pt for m in good
])
 
p2 = np.float32([
    k2[m.trainIdx].pt for m in good
])
```
 
The ratio test retains a match when its best descriptor match is sufficiently better than its second-best alternative.
 
The result is a collection of corresponding pixel coordinates from the two photographs.
 
### Step 3: Estimating camera movement
 
Finding corresponding points is only part of the problem. I also needed to understand how the camera moved between the two photographs.
 
This is where the Essential Matrix comes in.
 
The Essential Matrix represents the geometric relationship between two camera views. It relates corresponding image points and allows us to estimate the relative rotation and translation direction between the cameras.
 
I used RANSAC to estimate the Essential Matrix while rejecting matches that did not fit the underlying geometric relationship.
 
```python
E, mask = cv2.findEssentialMat(
    p1,
    p2,
    K,
    cv2.RANSAC,
    0.999,
    1.0
)
```
 
RANSAC repeatedly evaluates subsets of correspondences and identifies a model supported by a consistent group of points.
 
Once the Essential Matrix was estimated, I recovered the relative camera pose:
 
```python
_, R, t, mask = cv2.recoverPose(
    E,
    p1,
    p2,
    K,
    mask=mask
)
 
keep = mask.ravel() > 0
 
p1, p2 = p1[keep], p2[keep]
```
 
This provides:
 
- R: The relative rotation between the two camera positions.
- t: The direction of relative translation.
 
One important limitation is that the translation recovered from two images has an unknown magnitude.
 
In other words, the images can help determine the direction in which the camera moved, but they cannot independently tell us the actual distance it travelled.
 
This is why the baseline needs to be supplied separately if we want metric depth.
 
### Step 4: Recovering 3D points using triangulation
 
Now comes the most interesting part of the experiment: triangulation.
 
Each camera observes a 2D projection of a physical 3D point. Given the camera parameters and the corresponding image coordinates, we can construct a ray extending from each camera centre through the observed point.
 
The intersection of these rays gives us an estimate of the original 3D point.
 
![Two camera centres, two viewing rays and their intersection at a 3D point](ray_intersection.png)
 
I constructed the projection matrices for both camera positions:
 
```python
P1 = K @ np.hstack([
    np.eye(3),
    np.zeros((3, 1))
])
 
P2 = K @ np.hstack([
    R,
    t * BASELINE_MM
])
```
 
The first camera was treated as the reference camera, while the second camera's translation was scaled using the assumed baseline.
 
Then I passed the corresponding image points and projection matrices to OpenCV:
 
```python
X = cv2.triangulatePoints(
    P1,
    P2,
    p1.T,
    p2.T
)
 
X = (X[:3] / X[3]).T
```
 
The triangulation function returns homogeneous coordinates. Dividing the first three coordinates by the fourth converts them into ordinary 3D coordinates.
 
The resulting array contains the estimated 3D positions of the matched points relative to the first camera.
 
At this stage, I had moved beyond simply finding corresponding pixels. I now had a set of reconstructed 3D points.
 
### Step 5: Estimating the distance of the red box
 
The final step was to isolate the points belonging to the red box and estimate its depth.
 
I manually selected a bounding box around the object in the first photograph.
 
Using the bounding box coordinates, I filtered the reconstructed points to retain only those whose corresponding image locations fell inside the selected region.
 
```python
x, y, bw, bh = BOX
 
inside = (
    (p1[:, 0] > x) &
    (p1[:, 0] < x + bw) &
    (p1[:, 1] > y) &
    (p1[:, 1] < y + bh)
)
 
Xo = X[inside]
 
print(np.median(Xo[:, 2]) / 10, "cm")
```
 
I used the median Z coordinate instead of the mean.
 
This is because feature matching and triangulation can produce a few inaccurate 3D points. The median is generally less sensitive to such outliers than the average.
 
The resulting value provided an estimate of the box's depth relative to the first camera.
 
---
 
## The Result: How Far Was the Box?
 
The estimated distance of the red box was 56.7 cm, compared to its initial measured distance of approximately 60 cm.
 
---
 
## What I Learned
 
This experiment helped me connect several computer vision concepts that I had previously studied independently.
 
A few important takeaways:
 
- Camera calibration is fundamental: Incorrect camera parameters can affect every subsequent geometric calculation.
- Feature matching is not enough: Corresponding points need to satisfy the geometric constraints between the two camera views.
- RANSAC helps with unreliable matches: Not every detected correspondence represents the same physical point.
- Triangulation requires different viewpoints: If the camera barely moves, the rays intersect at shallow angles, making depth estimates unreliable.
- Translation has an unknown scale: Two-view geometry alone cannot recover absolute metric depth without additional information.
 
I also realized that the quality of the final depth estimate depends on the entire pipeline. Errors introduced during calibration, feature matching, pose estimation, and baseline measurement can accumulate.
 
---
 
## What's Next?
 
This experiment was my first practical attempt at recovering depth from multiple images. There are several things I want to improve before considering the result reliable.
 
### 1. Improve camera calibration
 
I want to capture sharper chessboard images with more variation in position, orientation, and distance. I also want to investigate the calibration results and reduce the reprojection error.
 
### 2. Measure the baseline accurately
 
Instead of assuming the distance between camera positions, I want to design a setup where the phone's movement can be measured. This will allow me to evaluate the estimated depth against a known ground-truth distance.
 
### 3. Experiment with more viewpoints
 
Two images are enough to introduce the basic idea of triangulation, but additional viewpoints can provide more information about the scene.
 
I want to explore how multiple images can be combined to reconstruct a more complete representation of an environment.
 
### 4. Explore Structure from Motion (SfM)
 
The next logical step is Structure from Motion.
 
Rather than manually supplying the camera movement, SfM aims to estimate camera poses and reconstruct sparse 3D scene points from multiple images.
 
This would allow me to move from a controlled two-image experiment towards reconstructing a scene using a sequence of photographs.
 
### 5. Explore Multi-View Stereo (MVS)
 
Once camera poses and sparse 3D points are available, Multi-View Stereo can be used to estimate denser scene geometry.
 
I want to understand how systems such as COLMAP combine these concepts to produce 3D reconstructions.
 
---
 
## Final Thoughts
 
What started as a simple question - How far is that box? - turned into an experiment involving several fundamental concepts of 3D computer vision.
 
I started with two ordinary smartphone photographs and ended up estimating camera movement, matching image features, and reconstructing 3D points using triangulation.
 
The result isn't a precise depth measurement yet, but the experiment helped me understand how much geometry and mathematics sit behind something that our eyes do effortlessly.
 
More importantly, it gave me a starting point for exploring 3D vision beyond conventional image classification and object detection.
 
Next goal: Moving from two photographs to reconstructing an entire scene in 3D.
 
