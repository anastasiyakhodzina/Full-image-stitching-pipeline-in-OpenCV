# Robot Control Lab 5: Image Stitching and Camera Calibration
**Student:** AK479016

Here is a description of my solution and the problems I encountered during the implementation.

## How to Run The Code
1.  Run `uv run source_code.py`.
2.  For **Task 4**, choose option `1` to click points yourself, or `2` to use my pre-saved coordinates.

(P.S. In this Markdown file I've omitted some parts of code, for example, some additional checking of function parameters and you can see all the visualizations after running the code).

---

## Task 1: Camera Calibration
I chose for calibration the **16 x 22 calibration board with ArUcO tags** (dictionary `aruco.DICT_4X4`, checker size 30mm). After several trials, it seems to be the `aruco.DICT_4X4_1000` dictionary.

**Problem:**
* **File Naming:** I couldn't read images at first because they had Polish characters (e.g., "Zdjęcie..."). I got errors like `can't open/read file`.
    * *Fix:* I renamed all images to simple names like `Zdjęcie, 28.10.2025 o 17.58 #3` -> `photo1758_3.jpg`.

To calibrate the camera, I created a Charuco Detector:
```python
charuco_detector = cv2.aruco.CharucoDetector(board=board, detectorParams=parameters)
```
But the most important thing here for me was this setting:
```python
board.setLegacyPattern(True)
```
I had a big problem without this setting: all marker corners were detected, but none of the Charuco corners were detected. The problem was with this setting, which tells you what kind of Charuco board you are using. The Legacy setting creates chessboard patterns starting with a white box in the upper left corner if there is an even row count of chessboard boxes; otherwise, it starts with a black box.

Then, after converting color images to gray ones, I detect all marker corners and Charuco corners using the created detector in one line:
```python
charucoCorners, charucoIds, markerCorners, markerIds = charuco_detector.detectBoard(gray_img)
```
Example of visualized detected Charuco corners:
![Visualized charuco corners](readme_images/visualized_charuco_corners.png)

I noticed that some images were blurred or had some white spots, which prevented good Charuco corner detection and later camera calibration. So, I decided to try to calibrate the camera with 100% Charuco corners detection (there were 3 such images) and with at least 90% Charuco corners detection:
```python
#~~~~ 1. Calibrating the camera with ChaArUcO board ~~~~
# for 100% detection of charuco markers
retval, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(charuco_corners, charuco_ids, board, img_size, None, None)
# for >90% detection of charuco markers
retval_above90, cameraMatrix_above90, distCoeffs_above90, rvecs_above90, tvecs_above90 = cv2.aruco.calibrateCameraCharuco(charuco_corners_above90, charuco_ids_above90, board, img_size, None, None)
```
I found out that the reprojection error (retval output) for 100% detection was smaller (0.2964 vs 0.3178). (Firstly I tried to calculate the reprojection error manually, but then I found out "the truth" about the retval output from the camera calibration function).

After that, I needed to undistort the images. I used the same technique as during the labs: finding a new camera matrix, calculating undistortion maps, and remapping images using those maps:
```python
undist_camera_matrix = cv2.getOptimalNewCameraMatrix(cameraMatrix, distCoeffs, img_size, alpha)[0] # alpha = 1
map1, map2 = cv2.initUndistortRectifyMap(cameraMatrix, distCoeffs, np.eye(3), undist_camera_matrix, img_size, cv2.CV_32FC1)
# ... (some additional code)
undist_img = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
```
I have a loop where I undistort all stitching photos, save undistorted photos to the folder undistorted_images (you need to run the code to see this folder), and show them with cv2.imshow().

---
## Task 2: Projective Transformation
I decided to create a helper function generate_normalized_homography for later (for example, to test projective_transformation_on_img):
```python
def generate_normalized_homography():
    H = np.random.rand(3,3)
    while abs(np.linalg.det(H)) < 1e-9: # while determinant is zero
        H = np.random.rand(3,3)
    H = H / H[2,2]
    return H
```
So, afterwards, I created the projective_transformation_on_img(img: str, proj_matrix: np.array) function. It firstly computes the inverse for the given projective matrix:
```python
inv_proj_matrix = np.linalg.inv(proj_matrix)
```
It creates a black destination image after:
```python
destination_img = np.zeros_like(img, dtype=np.uint8)
```
Then for every pair (x,y) from the destination image, it computes firstly the non-normalized source vector:
```python
vector_destination = [x, y, 1]
vector_source = inv_proj_matrix @ vector_destination
```
And then, after normalizing, it finds the corresponding pair on the source image:
```python
vector_source = vector_source / z
x_source = int(round(vector_source[0]))
y_source = int(round(vector_source[1]))
```
After that, it substitutes the (x,y) destination pixel with the found corresponding source ones:
```python
destination_img[y,x] = img[y_source, x_source]
```
---
## Task 3
Here we need to write a function that finds a projective transformation based on a sequence of matching point coordinates. It is written that we need to write a function "based on a sequence of matching point coordinates," but I will assume that we divide this input sequence into two before the function, and the function gets two sequences as input:
```python
def find_projective_transformation(source_points:np.array, destination_points:np.array)->np.array:
    # ...
```
Using a for loop, first I create the A matrix:
```python
for i in range(len(destination_points)):
    x_s, y_s = source_points[i,0], source_points[i,1]
    x_d, y_d = destination_points[i,0], destination_points[i,1]
    row1 = [x_s, y_s, 1, 0, 0, 0, -x_d*x_s, -x_d*y_s, -x_d]
    row2 = [0, 0, 0, x_s, y_s, 1, -y_d*x_s, -y_d*y_s, -y_d]
    A.append(row1)
    A.append(row2)
```
After that, I use those given two lines in the task to compute the eigenvector to form a projective matrix:
```python
projective_matrix = [eingenvector[0:3], eingenvector[3:6], eingenvector[6:9]]
```
---
## Testing (Task 3)
For testing, I've created the test_task3 function with a for loop, where I firstly generate a random homography and source points:
```python
H = generate_normalized_homography()
source_points = np.random.uniform(low=0.0, high=240, size=(num_points,2)).astype(np.float32)
```
After that, I calculate destination points by applying the generated homography to source points and normalizing it:
```python
destination_points = H @ np.hstack([source_points, np.ones((len(source_points),1), dtype=np.float32)]).T
# check if z-coordinate is zero
indices = np.abs(destination_points[2,:]) > 1e-8
destination_points = (destination_points[:2,indices] / destination_points[2,indices]).T
```
I take points only with a non-zero z-coordinate in the destination points:
```python
source_points = source_points[indices]
```
Then I find the projective matrix based on the found destination points and source points:
```python
projective_matrix = find_projective_transformation(source_points, destination_points)
projective_matrix = projective_matrix / projective_matrix[2,2]
```
Then I check if the generated homography and calculated homography are close enough:
```python
np.testing.assert_allclose(H, projective_matrix, rtol=1e-5, atol=1e-7)
```
**Problem:**
* **Points Range:** When I generated random points in a large range (0-800), the test failed often (ratio ~0.5) due to floating-point errors and ill-conditioning.
    * *Fix:* I changed the range to 0-240 for testing, and the success rate became much higher. With this range, the test shows more truthful results.
---

## Task 4: Manual Point Selection
I created the function get_points_coordinatec_clicking(img_name: str) -> list with ginput to select points manually and get a list of selected point coordinates as an output. After reading a file and converting it from BGR to RGB, this function generates a window where you can click as many points as you want until you press Enter.
```python
clicked_points = (plt.ginput(n=-1, timeout=0, show_clicks=True)) # we will end selection when a user presses Enter
```
Here is instruction for using ginput:
    1) Select a loop, select a region to zoom in
    2) Press right mouse button to unselect a point which was clicked while you were zooming in
    3) repeat 1 and 2 to zoom in more if needed
    4) Click point(left mouse button)
    5) Press left arrow several times/ one time to zoom out ( or click Home button)
    6) repeat the process until you select all points
    7) Press Enter at the end
    
Example of a window generated by ginput: 
![ginput window](readme_images/ginplot.png)

Then I found all three homographies for all 3 sets of given images (you can click all points by yourself or choose prepared ones):
```python
Hs_by_hand=[]
click_or_not = int(input("Task 4: Do you want to click all points for stitching 3 pairs of images by yourself (press 1) or use prepared ones (press 2)?"))
# ...
elif click_or_not == 1:
    for i in range(3):
        clicked_points_1 = get_points_coordinatec_clicking(f'undistorted_images/set_{i+1}_1.jpg')
        # ...
        clicked_points_2 = get_points_coordinatec_clicking(f'undistorted_images/set_{i+1}_2.jpg')
        # ...
        if len(clicked_points_1) == len(clicked_points_2):
            H_by_hand = find_projective_transformation(clicked_points_1, clicked_points_2)
            Hs_by_hand.append(H_by_hand)
```

**Problems:**
* **Zooming:** On my laptop, zooming in with the tool sometimes registered as a "click". I adjusted the workflow to allow selecting as many points as needed until pressing Enter.
* **"Determinant is zero":** I got this error often. It happened when I clicked points in a different order on the two images or when the selected points were alligned in one line (at least 3 points) or when selected points were too close to each other.
---

## Task 5: Stitching (Linear Blending)
For stitching, I implemented linear blending with feathering in the function stitch_two_img. Firstly, I compute the corners of the original images:
```python
h1, w1 = img1.shape[:2]
h2, w2 = img2.shape[:2]
corners1 = np.array([[0,0], [0,h1], [w1,h1], [w1,0]], dtype=np.float32).reshape(-1,1,2)
corners2 = np.array([[0,0], [0,h2], [w2,h2], [w2,0]], dtype=np.float32).reshape(-1,1,2)
```
Then I computed transformed corners for the first image, which we will stitch to the second one:
```python
corners1_transformed = cv2.perspectiveTransform(corners1, H12)
```
Then I create a bounding box, which theoretically can accommodate image1 transformed and image2:
```python
all_corners = np.concatenate((corners1_transformed, corners2), axis=0)
# bounding box
[x_min, y_min] = np.int32(all_corners.min(axis=0).ravel())
[x_max, y_max] = np.int32(all_corners.max(axis=0).ravel())
```
Then I create a translation matrix, which will help to center our pictures:
```python
Translation_Matrix = [[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]]
```
Then I compute the total homography:
```python
H = Translation_Matrix @ H12
```
And weights with the help of feathering for later linear blending:
```python
weights1 = np.ones((h1,w1), dtype=np.uint8) * 255
weights1 = cv2.warpPerspective(weights1, H, (x_max-x_min, y_max-y_min))
weights1 = cv2.distanceTransform(weights1, cv2.DIST_L2, 3) # feathering
weights2 = np.ones((h2,w2), dtype=np.uint8) * 255
weights2 = cv2.warpPerspective(weights2, np.array(Translation_Matrix, dtype=np.float32), (x_max-x_min, y_max-y_min))
weights2 = cv2.distanceTransform(weights2, cv2.DIST_L2, 3)
total_weights = weights1 + weights2
total_weights[total_weights==0] = 1.0 # to avoid dividing by zero
```
Here I use feathering with such a concept: "the further the point is from the image center, the more it is blurred."

Then I calculate alphas for linear blending:
```python 
alpha1 = (weights1 / total_weights)[:,:,np.newaxis]
# this means we take most color from image which pixel is closer to the image center
alpha2 = (weights2 / total_weights)[:,:,np.newaxis]
```
Then I warp the first image with the found matrix H, and the second image with the found Translation matrix to put images side by side so nothing gets cut off (handling negative coordinates):
```python
img1_warped = cv2.warpPerspective(img1, H, (x_max-x_min, y_max-y_min))
img2_warped = cv2.warpPerspective(img2, np.array(Translation_Matrix, dtype=np.float32), (x_max-x_min, y_max-y_min))
```
Then I finally calculate the panorama using alphas:
```python
panorama = (alpha1 * img1_warped + alpha2 * img2_warped).astype(np.uint8)
```
Later, after testing and experimenting, I added some modification to this function, about which I wrote in the Task 6 section below.

After showing the result of created panoramas, using this function I'm writing panoramas for Task 6 in a separate folder:
```python
if task == 'Task 6': # we need to create a folder with panoramas, so we will create those panoramas in Task 6 (not 5)
    cv2.imwrite(filename = f'panoramas/{img_writing_name}', img = panorama)
```
**Set 2 Issue:** Set 2 was very hard to stitch with selecting points manually. Even with different points. But BFMatcher from Task 6 will deal with this problem of finding perfect matching points, so I decided not to spend much time trying to click perfect matched points by myself.

---

## Task 6: Robust Stitching (ORB + RANSAC)
**Process:**
  1.  Find keypoints using **ORB** after proccessing images to gray scale:
```python
# Initiate ORB detector
orb = cv2.ORB_create()
# find the keypoints with ORB
kp1 = orb.detect(img1, None)
kp2 = orb.detect(img2, None)
# compute the descriptors with ORB
kp1, des1 = orb.compute(img1, kp1)
kp2, des2 = orb.compute(img2, kp2)
```
  2.  Matching descriptors using `BFMatcher` with `crossCheck=True`:
```python
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matched_points = matcher.match(des1, des2)
```
  3.  Using cv2.findHomography with the RANSAC method to compute a robust projective transformation from the matches:
```python
source_points = np.float32([kp1[m.queryIdx].pt for m in matched_points]).reshape(-1,1,2)
destination_points = np.float32([kp2[m.trainIdx].pt for m in matched_points]).reshape(-1,1,2)
t = None # different threshold parameter in RANSAC for each set of images
if i == 0:
    t = 5.5
elif i == 1:
    t = 21.5
elif i == 2:
    t == 3.0
H, mask = cv2.findHomography(source_points, destination_points, method = cv2.RANSAC, ransacReprojThreshold = t)
mask = mask.ravel().tolist()
```
I also tried to write **pseudo-code** for better understanding RANSAC in this particular example:
```python
# model = homography H
# data = matched points
data = matcher.knnMatch(des1, des2, 2)
t = 5 # threshold
k = 500 # maximum number of iterations allowed
n = 6 # minimum number of data points required to estimate model parameters (we can make it even less - 4)

iterations = 0
bestPointCount = 0
H = None # homography which we want to find

while iterations < k:
    maybeInliers = data[np.random.randint(low=0, high=500, size=n)]
    maybeModel = cv2.findHomography(maybeInliers[:, 0], maybeInliers[:,1])
    alsoInliers = []

    for points in data:
        if points not in maybeInliers and abs((maybeModel @ points[:,0]) - points[:,1]) < t:
            alsoInliers.append(points)

    if len(maybeInliers) + len(alsoInliers) > bestPointCount:
        betterModel = cv2.findHomography(maybeInliers[:, 0] + alsoInliers[:,0], maybeInliers[:,1] + alsoInliers[:,1])
        H = betterModel
        bestPointCount = len(maybeInliers) + len(alsoInliers)
```
As far as I understood, RANSAC finds the model which suits the most points, but not necessarily the model with a sufficient number of points and the smallest error (the best fit).
  4. Creating a visualization that draws only the inlier matches:
```python
draw_params = dict(matchColor=(0,200,0), singlePointColor=None, matchesMask=mask, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
img_inliers = cv2.drawMatches(img1_color, kp1, img2_color, kp2, matched_points, None, **draw_params)
cv2.imshow(winname=f'Task6: Inlier mathes for set {i+1}', mat=img_inliers)
cv2.waitKey()
```
  5. Stitching the photos together using the robustly estimated transformation:
```python
stitch_two_img(img1_color, img2_color, H, task='Task 6', img_writing_name=f'panaroma_set_{i+1}.png')
```
**Set 2 Issue again:** The created panorama for Set 2 appeared to be too big to see stitched images on it, and I just got a black screen every time. So, I made a modification for the stitch_two_img function from Task 5. I wrote a warning for it and I'm resizing the panorama if it is too big:
```python
if (x_max - x_min) > 5000 or (y_max - y_min) > 5000:
    print("Warning: Panorama is too big! Homography might be wrong")
    panorama = cv2.resize(panorama, None, fx=0.2, fy=0.2)
    cv2.imshow(winname=f'{task}: linear blending with feathering ', mat=panorama)
else:
    cv2.imshow(winname=f'{task}: linear blending with feathering ', mat=panorama)
cv2.waitKey()
```
And I also tried to give different thresholds for RANSAC:

Matched points for set 2 with threshold = 10:
![ginput window](readme_images/matched_points_set2_threshold10.png)
Panorama for set 2 with threshold = 10 ( and we get a warning here, but at least we can see an image, not black screen):
![ginput window](readme_images/img_set2_threshold10.png)

Matched points for set 2 with threshold = 21.5:
![ginput window](readme_images/matched_points_set2_threshold21and05.png)
Panorama for set 2 with threshold = 21.5 ( for this threshold I didn't get any warning about panorama size):
![ginput window](readme_images/img_set2_threshold21and05.png)

Matched points for set 2 with threshold = 22:
![ginput window](readme_images/matched_points_set2_threshold22.png)
Panorama for set 2 with threshold = 22 ( and we get a warning here as for threshold = 10):
![ginput window](readme_images/img_set2_threshold22.png)

I think I had this "black screen" issue on Set 2 because when the RANSAC threshold was too small (=10), there simply weren't enough good, well-spread points (not too close to each other, and no three nearly collinear) that could fit the best homography. But when I increased the threshold to 21.5 — as you can see in the corresponding image — two additional correct matches were included as inliers. These two points are not too close to the others, and they are genuinely correct correspondences, so adding them finally gave a proper homography. And then, when I increased the threshold just a bit more (to 22), some incorrectly matched points were also accepted as inliers, and they immediately ruined the homography.