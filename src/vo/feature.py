import cv2

# Detect ORB points. Related functions/APIs: v2.ORB_create, orb.detectAndCompute, cv2.BFMatcher or cv2.FlannBasedMatcher, cv2.drawMatches
# Derived from lab 4 task 4 for the orb section
def get_ORB_keypoints_and_match(grayscale_images):

    #Initialize
    orb = cv2.ORB_create(nfeatures=2000) #Needed more features for RANSAC
    keypoints_list = []
    descriptors_list = []
    # Using hamming as recommended by the documentation for ORB
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = []

    # Getting keypoints and descriptors
    for i,j in enumerate(grayscale_images):
        keypoints, descriptors = orb.detectAndCompute(j,None)
        keypoints_list.append(keypoints)
        descriptors_list.append(descriptors)

    # Matching pairs
    for k in range(1,len(grayscale_images)):
        keypoints_1, descriptors_1 = keypoints_list[k-1], descriptors_list[k-1]
        keypoints_2, descriptors_2 = keypoints_list[k], descriptors_list[k]

        # Get matches
        brute_force_match = bf.match(descriptors_1, descriptors_2)

        # Sorting the best matches and appending to list
        brute_force_match = sorted(brute_force_match, key=lambda x: x.distance)
        matches.append(list(brute_force_match))
    
    return keypoints_list, matches