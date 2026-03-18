import sys
import os
import cv2
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QPushButton, 
                             QLabel, QVBoxLayout, QWidget, QFileDialog)
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import Qt
from ultralytics import YOLO

class DetectorHabaneros(QMainWindow):
    def __init__(self):
        super().__init__()

        # --- Configuración de Rutas y Modelo ---
        self.ruta_script = os.path.dirname(os.path.abspath(__file__))
        self.ruta_modelo = os.path.join(os.path.dirname(self.ruta_script), "modelos", "best.pt")
        
        try:
            self.modelo = YOLO(self.ruta_modelo)
        except Exception as e:
            print(f"Error al cargar el modelo: {e}")

        # --- Configuración de la Ventana ---
        self.setWindowTitle("Clasificación de Chiles Habaneros")
        self.resize(900, 700)
        self.setStyleSheet("""
            QMainWindow { background-color: #121212; }
            QLabel { 
                color: #ecf0f1; 
                font-size: 14px; 
                border: 2px dashed #333; 
                border-radius: 10px;
                background-color: #1e1e1e;
            }
            QPushButton {
                background-color: #e67e22;
                color: white;
                font-weight: bold;
                font-size: 16px;
                padding: 12px;
                border-radius: 8px;
                border: none;
            }
            QPushButton:hover { background-color: #d35400; }
            QPushButton:pressed { background-color: #ba4a00; }
        """)

        # --- Interfaz de Usuario ---
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Botón para cargar
        self.btn_cargar = QPushButton("Seleccionar Imagen y Clasificar")
        self.btn_cargar.clicked.connect(self.procesar_imagen)
        layout.addWidget(self.btn_cargar)

        # Visor de imagen
        self.visor_imagen = QLabel("Haz clic en el botón de arriba para empezar")
        self.visor_imagen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.visor_imagen)

        # Contenedor principal
        contenedor = QWidget()
        contenedor.setLayout(layout)
        self.setCentralWidget(contenedor)

    def procesar_imagen(self):
        # 1. Abrir explorador de archivos
        ruta_img, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar Chile Habanero", "", "Imágenes (*.jpg *.jpeg *.png *.bmp)"
        )

        if ruta_img:
            # 2. Ejecutar YOLO
            resultados = self.modelo(ruta_img)
            imagen_bgr = resultados[0].plot() # Imagen con las cajas

            # 3. Convertir de OpenCV (BGR) a Formato compatible con PyQt (RGB)
            imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
            alto, ancho, canales = imagen_rgb.shape
            bytes_por_linea = canales * ancho
            
            q_img = QImage(imagen_rgb.data, ancho, alto, bytes_por_linea, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)

            # 4. Escalar imagen para que quepa en el visor sin deformarse
            self.visor_imagen.setPixmap(pixmap.scaled(
                self.visor_imagen.width(), 
                self.visor_imagen.height(), 
                Qt.AspectRatioMode.KeepAspectRatio, 
                Qt.TransformationMode.SmoothTransformation
            ))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    ventana = DetectorHabaneros()
    ventana.show()
    sys.exit(app.exec())