# /// script
# dependencies = [
#   "opencv-contrib-python",
#   "numpy",
#   "matplotlib",
# ]
# ///

import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
#-----------Task1--------------

all_calibrating_images = [r'calibration/photo1759_2.jpg', r'calibration/photo1803.jpg', r'calibration/photo1803_2.jpg', r'calibration/photo1803_3.jpg',  r'calibration/photo1803_4.jpg', r'calibration/photo1803_5.jpg', r'calibration/photo1804.jpg',  r'calibration/photo1804_2.jpg', r'calibration/photo1804_3.jpg', r'calibration/photo1804_4.jpg', r'calibration/photo1805.jpg', r'calibration/photo1805_2.jpg']

# creating folders for images with detected markers, charuco detected corners, undistorted images and panoramas
os.makedirs('markers_visualization', exist_ok=True)
os.makedirs('charuco_corners_visualization', exist_ok=True)
os.makedirs('undistorted_images', exist_ok=True)
os.makedirs('panoramas', exist_ok=True)

#detecting markers
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
board = cv2.aruco.CharucoBoard(size = (22,16), squareLength = 30, markerLength = 22, dictionary=dictionary )
board.setLegacyPattern(True)
parameters = cv2.aruco.DetectorParameters()

charuco_detector = cv2.aruco.CharucoDetector(board  = board, detectorParams=parameters)

charuco_corners = []
charuco_ids = []
img_size = None
calibrating_images = []

charuco_corners_above90 = []
charuco_ids_above90 = []
img_size = None
calibrating_images_above90 = []
for cal_img_iterate in all_calibrating_images:
    cal_img=cv2.imread(cal_img_iterate)
    gray_img = cv2.cvtColor(cal_img, cv2.COLOR_BGR2GRAY)
    charucoCorners, charucoIds, markerCorners, markerIds = charuco_detector.detectBoard(gray_img)
    len_list_charuco_corners = 0
    try:
        len_list_charuco_corners = len(charucoCorners)
        #print(len_list_charuco_corners)
    except:
        pass
    #~~~~ 2. Visualizing the detected patterns ~~~~
    # visualizing for marker corners
    cal_img_draw = cal_img.copy()
    cv2.aruco.drawDetectedMarkers(cal_img_draw ,markerCorners,markerIds)
    cv2.imshow(winname=f'Task 1: drawing detected markers for {cal_img_iterate}', mat=cal_img_draw)
    cv2.waitKey()
    cv2.imwrite(filename = f'markers_visualization/visualized_markers_{os.path.basename(cal_img_iterate)}', img = cal_img_draw)
    
    # choosing best calibrating images
    if len_list_charuco_corners > 284:
        try:
            # visualizing for charuco corners
            cal_img_draw2 = cal_img.copy()
            cv2.aruco.drawDetectedCornersCharuco(cal_img_draw2, charucoCorners, charucoIds)
            cv2.imshow(winname=f'Task 1: visualing charuco corners for  {cal_img_iterate}', mat=cal_img_draw2)
            cv2.waitKey()
            cv2.imwrite(filename = f'charuco_corners_visualization/visualized_charuco_corners_{os.path.basename(cal_img_iterate)}', img = cal_img_draw2)

            charuco_corners_above90.append(charucoCorners)
            charuco_ids_above90.append(charucoIds)
            calibrating_images_above90.append(cal_img_iterate)

            if len_list_charuco_corners== 15 * 21:
                charuco_corners.append(charucoCorners)
                charuco_ids.append(charucoIds)
                calibrating_images.append(cal_img_iterate)
        except:
                    pass
    if img_size is None:
        img_size = (cal_img.shape[1], cal_img.shape[0])

cv2.destroyAllWindows()


#~~~~ 1. Calibrating the camera with ChaArUcO board ~~~~
# for 100% detection  of charuco markers
retval, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(charuco_corners, charuco_ids, board, img_size, None, None )
# for >90% detection  of charuco markers
retval_above90, cameraMatrix_above90, distCoeffs_above90, rvecs_above90, tvecs_above90 = cv2.aruco.calibrateCameraCharuco(charuco_corners_above90, charuco_ids_above90, board, img_size, None, None )

#~~~~ 3. Undistorting the stitching photos ~~~~
stitching_img = [r'images/set_1_1.jpg', r'images/set_1_2.jpg', r'images/set_2_1.jpg', r'images/set_2_2.jpg', r'images/set_2_2.jpg', r'images/set_3_1.jpg', r'images/set_3_2.jpg']

# Calculating undistorted camera matrix
alpha = 1 
# I will use camera for which calibration were chosen images with 100% detection of charuco markers , because it has smaller reprojection error
undist_camera_matrix = cv2.getOptimalNewCameraMatrix(cameraMatrix, distCoeffs, img_size, alpha)[0]

# Calculating undistortion maps
map1, map2 = cv2.initUndistortRectifyMap(cameraMatrix, distCoeffs, np.eye(3), undist_camera_matrix, img_size, cv2.CV_32FC1)

# Using maps to undistort an image
undist_stiching_img_objects = []
for stich_img in stitching_img:
    img = cv2.imread(stich_img)
    undist_img = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
    undist_stiching_img_objects.append(undist_img)
    cv2.imwrite(filename = f'undistorted_images/{os.path.basename(stich_img)}', img = img)

    # Show original and undistorted side by side
    cv2.imshow(winname = f'Task 1: Showing original and undistorted side by side for {stich_img}', mat = cv2.resize(src= cv2.hconcat([img, undist_img]),dsize = None,  fx=0.5, fy = 0.5))
    cv2.waitKey()
cv2.destroyAllWindows()

# ~~~~ Reprojection errors ~~~~
print(f'Reprojection error for 100% detection charuco markers : ', retval)
print(f'Reprojection error for >90% detection charuco markers : ', retval_above90)


#-----------Task2--------------
def generate_normalized_homography():
    H = np.random.rand(3,3)
    while abs(np.linalg.det(H)) < 1e-9: # while determinant is zero
        H = np.random.rand(3,3)
    H = H /H[2,2]
    return H

def projective_transformation_on_img(img: str, proj_matrix: np.array):
    if abs(np.linalg.det(proj_matrix)) < 1e-9:#checking if determinant is zero
        raise ValueError('determinant of projection matrix is zero')
    else:
        #computing inverse of projection matrix
        inv_proj_matrix = np.linalg.inv(proj_matrix) 
    img_name = os.path.basename(img)
    img = cv2.imread(img)
    destination_img = np.zeros_like(img, dtype=np.uint8)

    height, width, channels = img.shape
    for y in range(height):
        for x in range(width):

            vector_destination = [x, y, 1]

            vector_source = inv_proj_matrix @ vector_destination

            # normalazing vector_source with z-coordinate
            z = vector_source[2]
            if z != 0:
                vector_source = vector_source / z
                x_source = int(round(vector_source[0]))
                y_source = int(round(vector_source[1]))

                if (0<=x_source<width) and (0<=y_source<height):
                    destination_img[y,x] = img[y_source, x_source] 
    
    cv2.imshow(winname = img_name, mat = cv2.resize(src= cv2.hconcat([img, destination_img]),dsize = None,  fx=0.5, fy = 0.5))
    cv2.waitKey()
    cv2.destroyAllWindows()


#-----------Task3--------------
# it's written that we need to write a function 'based on a sequencE of matching point coordinates', 
# but I will assume that we divide this input sequence into two before the function and 
# the function gets two sequencES as an input 
def find_projective_transformation(source_points:np.array, destination_points:np.array)->np.array:
    #creating matrix A
    A = []
    for i in range(len(destination_points)):
        x_s, y_s = source_points[i,0], source_points[i,1]
        x_d, y_d = destination_points[i,0], destination_points[i,1]

        row1 = [x_s, y_s, 1, 0, 0, 0, -x_d*x_s, -x_d*y_s, -x_d]
        row2 = [0, 0, 0, x_s, y_s, 1, -y_d*x_s, -y_d*y_s, -y_d]
        
        A.append(row1)
        A.append(row2)
    A = np.array(A, dtype=np.float32)

    _, _, V = np.linalg.svd(A)
    eingenvector = V[-1, :]

    projective_matrix = [eingenvector[0:3], eingenvector[3:6], eingenvector[6:9]]

    return np.array(projective_matrix, dtype=np.float32)


def test_task3(find_projective_transformation, iterations = 20, num_points = 500):
    print('TASK 3 TEST')
    successes = 0
    fails = 0
    for i in range(iterations):
        H = generate_normalized_homography()

        source_points = np.random.uniform(low=0.0, high = 240, size = (num_points,2)).astype(np.float32)
        destination_points = H @ np.hstack([source_points, np.ones((len(source_points),1), dtype=np.float32)]).T

        # check if z-coordinate is zero
        indices=np.abs(destination_points[2,:])>1e-8

        destination_points = (destination_points[:2,indices]/destination_points[2,indices]).T
        source_points = source_points[indices]

        if len(source_points)<4:
            print(f'To small number of valid points to find projective matrix in {i} iteration, this iteration is omitted')
            continue

        projective_matrix = find_projective_transformation(source_points, destination_points)
        if abs(projective_matrix[2,2])<1e-8:
            print("can't normalize founded projective matrix in {i} iteration, because P33 = 0, this iteration is omitted ")
            continue
        projective_matrix = projective_matrix/projective_matrix[2,2]

        try:
            np.testing.assert_allclose(H, projective_matrix, rtol = 1e-5, atol=1e-7)
            print(f' success in {i} iteration')
            successes +=1
        except AssertionError: 
            print(f' FAIL in {i} iteration')
            fails+=1
    print(f'fails/(successes+fails) = {fails}/{iterations} = {fails/iterations}')
    print('end of testing.')

test_task3(find_projective_transformation)


#-----------Task4--------------
def get_points_coordinatec_clicking(img_name: str)->list:
    img = cv2.imread(img_name) # BGR image
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # RGB image
    plt.imshow(img)
    plt.title(img_name+' Zoom in-use loup and then Press right mouse button every time,Select point-left mouse button,Zoom out-Left arrow, End-Enter')
    """
    Here is more described instruction for using ginput:
    1) Select a loop, select a region to zoom in
    2) Press right mouse button to unselect a point which was clicked while you were zooming in
    3) repeat 1 and 2 to zoom in more if needed
    4) Click point(left mouse button)
    5) Press left arrow several times/ one time to zoom out ( or click Home button)
    6) repeat the process until you select all points
    7) Press Enter at the end
    """
    clicked_points=(plt.ginput(n=-1, timeout=0, show_clicks=True))#we will end selection when a user presses Enter
    plt.close()
    clicked_points = np.array(clicked_points, dtype=np.float32)
    print('TASK 4 \n number of clicked_points = ', len(clicked_points), '\n for image = ',img_name)
    
    return clicked_points

#finding projective transformation for pairs of photos in 'undistorted_images' folder
Hs_by_hand=[]
click_or_not = int(input("Task 4: Do you want to click all points for stitching 3 pairs of images by yourself(press 1) or use prepared ones(press2)?"))
if click_or_not == 2:
    for i in range(3):
        if i == 0:
            clicked_points_1 =np.array([[321.9327 , 639.9825 ], 
                                        [776.0956 , 641.80884],
                                        [403.8669 , 491.94086],
                                        [415.91162, 491.8917 ],
                                        [720.90735, 498.83932],
                                        [739.7856 , 498.93765]])
            clicked_points_2 = np.array([[388.7812 , 792.83813],
                                        [834.1203 , 804.78815],
                                        [469.97888 ,637.983  ],
                                        [481.8597,  637.9302 ],
                                        [787.98334 ,647.2289 ],
                                        [806.0131 , 647.0263 ]])
        elif i == 1:
            clicked_points_1 = np.array([[497.3761  ,784.01025],
                                        [584.8965 , 802.0458 ],
                                        [860.94806 ,894.0912 ],
                                        [748.8658 , 897.09735]])
            clicked_points_2 =np.array([[536.0934  ,  47.916237],
                                        [624.7289 ,   65.21301 ],
                                        [901.0368  , 163.81111 ],
                                        [788.8953  , 163.32756 ]])
        elif i == 2:
            clicked_points_1 = np.array([[411.00638, 735.7614 ],
                                        [884.13696, 747.9571 ],
                                        [569.13116 ,592.9847 ],
                                        [832.6012 , 584.18585]])
            clicked_points_2 =np.array([[ 727.881  ,  795.7282 ],
                                        [1194.831   , 842.0245 ],
                                        [ 897.0853  , 665.08514],
                                        [1160.1742  , 672.73065]])
        if len(clicked_points_1)==len(clicked_points_2):
            H_by_hand=find_projective_transformation(clicked_points_1, clicked_points_2)
            Hs_by_hand.append(H_by_hand)
            #checking 
            #projective_transformation_on_img(f'undistorted_images/set_{i+1}_1.jpg', H_by_hand)

elif click_or_not == 1:
    for i in range(3):
        clicked_points_1=get_points_coordinatec_clicking(f'undistorted_images/set_{i+1}_1.jpg')
        print(clicked_points_1)
        clicked_points_2=get_points_coordinatec_clicking(f'undistorted_images/set_{i+1}_2.jpg')
        print(clicked_points_2)
        if len(clicked_points_1)==len(clicked_points_2):
            H_by_hand=find_projective_transformation(clicked_points_1, clicked_points_2)
            Hs_by_hand.append(H_by_hand)
            #checking 
            #projective_transformation_on_img(f'undistorted_images/set_{i+1}_1.jpg', H_by_hand)


#-----------Task5--------------
def stitch_two_img(img1_name, img2_name, H12, task, img_writing_name=None):
    if type(img1_name) == str and type(img2_name) == str:
        img1=cv2.imread(img1_name)
        img2=cv2.imread(img2_name)
    else:
        img1 = img1_name
        img2= img2_name

    h1,w1 = img1.shape[:2]
    h2,w2 = img2.shape[:2]

    corners1=np.array([[0,0],[0,h1],[w1,h1],[w1,0]],dtype=np.float32).reshape(-1,1,2)
    corners2=np.array([[0,0],[0,h2],[w2,h2],[w2,0]],dtype=np.float32).reshape(-1,1,2)

    corners1_transformed = cv2.perspectiveTransform(corners1, H12)
    # we will stitch projected image1 with image2
    all_corners = np.concatenate((corners1_transformed, corners2), axis = 0)

    # bounding box which can acсomodate image1 transformed and image2
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel())
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel())

    # creating translation matrix to center our pictures and not to cut them
    Translation_Matrix = [[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]]
    
    H = Translation_Matrix @ H12
    
    weights1 = np.ones((h1,w1), dtype=np.uint8) * 255
    weights1 = cv2.warpPerspective(weights1, H, (x_max-x_min, y_max-y_min))
    weights1=cv2.distanceTransform(weights1, cv2.DIST_L2, 3)#feathering
    weights2=np.ones((h2,w2), dtype=np.uint8)*255
    weights2 = cv2.warpPerspective(weights2, np.array(Translation_Matrix, dtype=np.float32), (x_max-x_min, y_max-y_min))
    weights2=cv2.distanceTransform(weights2, cv2.DIST_L2, 3)
    total_weights = weights1 + weights2
    total_weights[total_weights==0]=1.0#to avoid dividing by zero


    alpha1=(weights1/total_weights)[:,:,np.newaxis]
    # this means we take most color from image which pixel is closer to the image center
    alpha2=(weights2/total_weights)[:,:,np.newaxis]

    img1_warped = cv2.warpPerspective(img1, H, (x_max-x_min, y_max-y_min))
    img2_warped = cv2.warpPerspective(img2, np.array(Translation_Matrix, dtype=np.float32), (x_max-x_min, y_max-y_min))

    panorama = (alpha1 * img1_warped + alpha2 * img2_warped).astype(np.uint8)
    if (x_max - x_min) > 5000 or (y_max - y_min) > 5000:
        print("Warning: Panorama is too big! Homography might be wrong")
        panorama = cv2.resize(panorama, None, fx=0.2, fy=0.2)
        cv2.imshow(winname=f'{task}: linear blending with feathering ', mat = panorama)
    else:
        cv2.imshow(winname=f'{task}: linear blending with feathering ', mat = panorama)
    cv2.waitKey()

    if task == 'Task 6': # we need to create a folder with panoramas, so we will create those panoramas in Task 6 ( not 5)
        cv2.imwrite(filename = f'panoramas/{img_writing_name}', img = panorama)

for i in range(3):
    stitch_two_img(f'undistorted_images/set_{i+1}_1.jpg', f'undistorted_images/set_{i+1}_2.jpg',Hs_by_hand[i], task = 'Task 5' )
    cv2.destroyAllWindows()



#-----------Task6--------------
for i in range(3):
    img1_color = cv2.imread(f'undistorted_images/set_{i+1}_1.jpg')
    img2_color = cv2.imread(f'undistorted_images/set_{i+1}_2.jpg')
    img1= cv2.cvtColor(img1_color, cv2.COLOR_BGR2GRAY)
    img2= cv2.cvtColor(img2_color, cv2.COLOR_BGR2GRAY)
    #1) Finding keypoints and descriptors using ORB
    # Initiate ORB detector
    orb = cv2.ORB_create()
    
    # find the keypoints with ORB
    kp1 = orb.detect(img1,None)
    kp2 = orb.detect(img2,None)

    # compute the descriptors with ORB
    kp1, des1 = orb.compute(img1, kp1)
    kp2, des2 = orb.compute(img2, kp2)
    
    #2) Matching the descriptors between the two images
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matched_points = matcher.match(des1, des2)

    #3) Using cv2.findHomography with the RANSAC method to compute a robust projective transformation from the matches
    # model = homography H
    # data = matched points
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

    #4) Creating a visualization that draws only the inlier matches (the ones that are consistent with the found homography)
    draw_params = dict(matchColor=(0,200,0), singlePointColor = None, matchesMask=mask, flags = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    img_inliers = cv2.drawMatches(img1_color, kp1, img2_color, kp2, matched_points, None, **draw_params)
    cv2.imshow(winname = f'Task6: Inlier mathes for set {i+1}', mat = img_inliers)
    cv2.waitKey()

    #5) Stitching the photos together using the robustly estimated transformation
    stitch_two_img(img1_color, img2_color, H, task = 'Task 6', img_writing_name =f'panaroma_set_{i+1}.png')