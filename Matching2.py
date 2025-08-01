import cv2
import numpy as np
import math

EMA_ALPHA = 0.08      
MIN_ROI_AREA = 900      

plantilla_gris= None
seleccion_roi = False
roi_box = []
roi_box_temp = []
angulo_suave = None
pts_suave = None
kp_template = None
des_template = None

orb = cv2.ORB_create(1000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

def crear_roi(event, x, y, flags, param):
    global roi_box, roi_box_temp, plantilla_gris, seleccion_roi, kp_template, des_template, angulo_suave, pts_suave
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_box = [(x, y)]
        roi_box_temp.clear()
    elif event == cv2.EVENT_MOUSEMOVE and len(roi_box) == 1:
        roi_box_temp[:] = [roi_box[0], (x, y)]
    elif event == cv2.EVENT_LBUTTONUP:
        roi_box.append((x, y))
        x1, y1 = roi_box[0]
        x2, y2 = roi_box[1]
        x_min, x_max = sorted([x1, x2])
        y_min, y_max = sorted([y1, y2])
        width = x_max - x_min
        height = y_max - y_min

        if width * height < MIN_ROI_AREA:
            print("ROI muy pequeño. Intenta nuevamente")
            roi_box.clear()
            roi_box_temp.clear()
            return

        roi_color = frame[y_min:y_max, x_min:x_max]
        plantilla_gris= cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
        kp_template, des_template = orb.detectAndCompute(plantilla_gris, None)
        seleccion_roi = True
        angulo_suave = None
        pts_suave = None
        roi_box_temp.clear()

def dibujar_ejes(img, center, angle, length=50):
    rad = math.radians(angle)
    cos = math.cos(rad)
    sin = math.sin(rad)

    x_end = (int(center[0] + length * cos), int(center[1] + length * sin))
    y_end = (int(center[0] - length * sin), int(center[1] + length * cos))

    cv2.line(img, center, x_end, (0, 0, 255), 2) 
    cv2.line(img, center, y_end, (0, 255, 0), 2)  

cap = cv2.VideoCapture(0)
cv2.namedWindow("Frame")
cv2.setMouseCallback("Frame", crear_roi)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    imgGris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if len(roi_box_temp) == 2:
        pt1 = roi_box_temp[0]
        pt2 = roi_box_temp[1]
        cv2.rectangle(frame, pt1, pt2, (255, 0, 0), 2)

    if seleccion_roi and plantilla_gris is not None:
        kp_frame, des_frame = orb.detectAndCompute(imgGris, None)

        if des_frame is not None and len(kp_frame) > 10:
            matches = bf.knnMatch(des_template, des_frame, k=2)
            det_ok = [m for m, n in matches if m.distance < 0.75 * n.distance]

            if len(det_ok) >= 10:
                src_pts = np.float32([kp_template[m.queryIdx].pt for m in det_ok]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in det_ok]).reshape(-1, 1, 2)

                M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC)

                if M is not None:
                    h, w = plantilla_gris.shape
                    esquinas = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
                    proyeccion = cv2.transform(esquinas, M)

                    proyeccion_np = proyeccion.reshape(-1, 2)
                    if pts_suave is None:
                        pts_suave = proyeccion_np.copy()
                    else:
                        pts_suave = (1 - EMA_ALPHA) * pts_suave + EMA_ALPHA * proyeccion_np
                    pts_proyeccion = np.int32(pts_suave)

                    angulo = math.degrees(math.atan2(M[0, 1], M[0, 0]))
                    if angulo_suave is None:
                        angulo_suave = angulo
                    else:
                        angulo_suave = (1 - EMA_ALPHA) * angulo_suave + EMA_ALPHA * angulo

                    M_c = cv2.moments(pts_proyeccion)
                    if M_c['m00'] != 0:
                        cx = int(M_c['m10'] / M_c['m00'])
                        cy = int(M_c['m01'] / M_c['m00'])
                        center = (cx, cy)
                        cv2.putText(frame, f"Coords: {cx} {cy}", (10, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                  
                        cv2.polylines(frame, [pts_proyeccion], isClosed=True, color=(0, 255, 255), thickness=2)
                        dibujar_ejes(frame, center, angulo_suave)
                        cv2.putText(frame, f"Angulo: {angulo_suave:.1f}", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1)

    if key == ord('0'):
        break
    elif key == ord('5'):
        seleccion_roi = False
        plantilla_gris = None
        roi_box.clear()
        roi_box_temp.clear()
        kp_template = None
        des_template = None
        angulo_suave = None
        pts_suave = None

cap.release()
cv2.destroyAllWindows()
