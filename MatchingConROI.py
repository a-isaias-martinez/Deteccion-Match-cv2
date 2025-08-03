import cv2
import numpy as np
import math
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import time

EMA_ALPHA = 0.08
MIN_ROI_AREA = 900

plantilla_gris = None
seleccion_roi = False
roi_box = []
roi_box_temp = []
angulo_suave = None
pts_suave = None
kp_template = None
des_template = None
frame = None

orb = cv2.ORB_create(1000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

root = tk.Tk()
root.title("Tracking OpenCV + Tkinter")

angle_var = tk.StringVar(value="---")
coords_var = tk.StringVar(value="---")
ema_var = tk.StringVar(value=f"{EMA_ALPHA:.2}")

canvas = tk.Label(root)
canvas.grid(row=0, column=0, columnspan=3)

tk.Label(root, text="Ángulo:").grid(row=1, column=0, sticky="e")
tk.Label(root, textvariable=angle_var).grid(row=1, column=1, sticky="w")

tk.Label(root, text="Coordenadas:").grid(row=2, column=0, sticky="e")
tk.Label(root, textvariable=coords_var).grid(row=2, column=1, sticky="w")

tk.Label(root, text="Valor Ema:").grid(row=1, column=1, sticky="e")
tk.Label(root, textvariable=ema_var).grid(row=1, column=2, sticky="w")

def update_ema(val):
    global EMA_ALPHA
    EMA_ALPHA = float(val)
    ema_var.set(f"{EMA_ALPHA:.2}")

ema_slider = ttk.Scale(root, from_=0.0, to=0.2, value=EMA_ALPHA, command=update_ema, orient='horizontal', length=400)
ema_slider.grid(row=3, column=1, columnspan=2)
tk.Label(root, text="EMA Alpha").grid(row=3, column=0)

def reset_roi():
    global seleccion_roi, plantilla_gris, roi_box, roi_box_temp, kp_template, des_template, angulo_suave, pts_suave
    seleccion_roi = False
    plantilla_gris = None
    roi_box.clear()
    roi_box_temp.clear()
    kp_template = None
    des_template = None
    angulo_suave = None
    pts_suave = None
    angle_var.set("---")
    coords_var.set("---")

def save_frame():
    if frame is not None:
        timestamp = int(time.time())
        cv2.imwrite(f"frame_{timestamp}.jpg", frame)
        print("Frame guardado")

tk.Button(root, text="Reset ROI", command=reset_roi).grid(row=4, column=0)
tk.Button(root, text="Guardar Frame", command=save_frame).grid(row=4, column=1)
tk.Button(root, text="Salir", command=root.quit).grid(row=4, column=2)

def on_mouse_down(event):
    roi_box.clear()
    roi_box.append((event.x, event.y))
    roi_box_temp.clear()

def on_mouse_drag(event):
    if roi_box:
        roi_box_temp[:] = [roi_box[0], (event.x, event.y)]

def on_mouse_up(event):
    global plantilla_gris, seleccion_roi, kp_template, des_template, angulo_suave, pts_suave
    roi_box.append((event.x, event.y))
    x1, y1 = roi_box[0]
    x2, y2 = roi_box[1]
    x_min, x_max = sorted([x1, x2])
    y_min, y_max = sorted([y1, y2])
    width = x_max - x_min
    height = y_max - y_min

    if width * height < MIN_ROI_AREA:
        print("ROI muy pequeño")
        roi_box.clear()
        roi_box_temp.clear()
        return

    plantilla_gris = cv2.cvtColor(frame[y_min:y_max, x_min:x_max], cv2.COLOR_BGR2GRAY)
    kp_template, des_template = orb.detectAndCompute(plantilla_gris, None)
    seleccion_roi = True
    angulo_suave = None
    pts_suave = None
    roi_box_temp.clear()

canvas.bind("<ButtonPress-1>", on_mouse_down)
canvas.bind("<B1-Motion>", on_mouse_drag)
canvas.bind("<ButtonRelease-1>", on_mouse_up)

def dibujar_ejes(img, center, angle, length=50):
    rad = math.radians(angle)
    cos = math.cos(rad)
    sin = math.sin(rad)

    x_end = (int(center[0] + length * cos), int(center[1] + length * sin))
    y_end = (int(center[0] - length * sin), int(center[1] + length * cos))

    cv2.line(img, center, x_end, (0, 0, 255), 2)
    cv2.line(img, center, y_end, (0, 255, 0), 2)

def video_loop():
    global frame, pts_suave, angulo_suave

    ret, frame_local = cap.read()
    if not ret:
        root.after(10, video_loop)
        return
    frame = frame_local.copy()
    imgGris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if len(roi_box_temp) == 2:
        pt1, pt2 = roi_box_temp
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

                        coords_var.set(f"{cx}, {cy}")
                        angle_var.set(f"{angulo_suave:.1f}°")

                        cv2.polylines(frame, [pts_proyeccion], isClosed=True, color=(0, 255, 255), thickness=2)
                        dibujar_ejes(frame, center, angulo_suave)

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    imgtk = ImageTk.PhotoImage(image=img_pil)
    canvas.imgtk = imgtk
    canvas.configure(image=imgtk)

    root.after(10, video_loop)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,1080)
video_loop()
root.mainloop()

cap.release()
cv2.destroyAllWindows()