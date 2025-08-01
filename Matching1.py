import cv2
import numpy as np
import math

plantilla_gris = None
region_roi = False
kp_template = None
des_template = None
orb = cv2.ORB_create(1000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

ema_alpha = 0.2  
angulo_suave = None
pts_suave = None


def roi_seleccion(event, x, y, flags, param):
    global plantilla_gris, region_roi, kp_template, des_template
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_box.clear()
        roi_box.append((x, y))
    elif event == cv2.EVENT_LBUTTONUP:
        roi_box.append((x, y))
        x1, y1 = roi_box[0]
        x2, y2 = roi_box[1]

        roi_color = frame[min(y1,y2):max(y1,y2), min(x1,x2):max(x1,x2)]
        plantilla_gris = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
        kp_template, des_template = orb.detectAndCompute(plantilla_gris, None)
        region_roi = True

def angulos(img, center, angle, length=50):
    rad = math.radians(angle)
    cos = math.cos(rad)
    sin = math.sin(rad)

    x_end = (int(center[0] + length * cos), int(center[1] + length * sin))
    y_end = (int(center[0] - length * sin), int(center[1] + length * cos))

    cv2.line(img, center, x_end, (0, 0, 255), 2)  
    cv2.line(img, center, y_end, (0, 255, 0), 2)  

def extraer_angulo(H):

    theta = -math.atan2(H[0,1], H[0,0])
    angle_deg = math.degrees(theta)
    return angle_deg

cap = cv2.VideoCapture(0)
cv2.namedWindow("Frame")
roi_box = []
cv2.setMouseCallback("Frame", roi_seleccion)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if region_roi and plantilla_gris is not None:
        kp_frame, des_frame = orb.detectAndCompute(img_gris, None)

        if des_frame is not None and len(kp_frame) > 10:
            matches = bf.knnMatch(des_template, des_frame, k=2)

            selec_ok = []
            for m,n in matches:
                if m.distance < 0.75 * n.distance:
                    selec_ok.append(m)

            if len(selec_ok) >= 10:
                src_pts = np.float32([kp_template[m.queryIdx].pt for m in selec_ok]).reshape(-1,1,2)
                dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in selec_ok]).reshape(-1,1,2)

                H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

                if H is not None:
                    h, w = plantilla_gris.shape
                    esquinas = np.float32([[0,0], [w,0], [w,h], [0,h]]).reshape(-1,1,2)
                    proyeccion = cv2.perspectiveTransform(esquinas, H)

                    proyeccion_np = proyeccion.reshape(-1, 2) 
                    if pts_suave is None:
                        pts_suave = proyeccion_np.copy()
                    else:
                        pts_suave = (1 - ema_alpha) * pts_suave + ema_alpha * proyeccion_np
                    pts_proyeccion = np.int32(pts_suave)

                    angle = extraer_angulo(H)
                    if angulo_suave is None:
                        angulo_suave = angle
                    else:
                        angulo_suave = (1 - ema_alpha) * angulo_suave + ema_alpha * angle

                    M = cv2.moments(pts_proyeccion)
                    if M['m00'] != 0:
                        cx = int(M['m10'] / M['m00'])
                        cy = int(M['m01'] / M['m00'])
                        centroide = (cx, cy)

                        cv2.polylines(frame, [pts_proyeccion], isClosed=True, color=(0,255,255), thickness=2)
                        angulos(frame, centroide, angulo_suave)
                        cv2.putText(frame, f"Angle: {angulo_suave:.2f}", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)


    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1)
    if key == ord('0'):
        break
    elif key == ord('5'):
        region_roi = False
        plantilla_gris = None
        kp_template = None
        des_template = None

cap.release()
cv2.destroyAllWindows()
