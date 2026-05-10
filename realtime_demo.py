import cv2
import torch
import numpy as np
import os
import sys

# 1. MODEL YÜKLEME (Senin yerel dizinine göre ayarlandı)
sys.path.append(os.path.join(os.getcwd(), 'models'))
try:
    from resnet import resnet34
except ImportError:
    print("HATA: 'models/resnet.py' bulunamadı. Lütfen klasör yapısını kontrol edin.")
    sys.exit()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = resnet34(num_classes=7).to(device)

# Ağırlık dosyasını yükle (best.pth dosyasını weights klasörüne koyduğunu varsayıyoruz)
model_path = "weights/best.pth" 
if os.path.exists(model_path):
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model başarıyla yüklendi! Kamera açılıyor...")
else:
    print(f"HATA: Ağırlık dosyası ({model_path}) bulunamadı.")
    sys.exit()

# 2. YÜZ TESPİTİ İÇİN OPENCV HAAR CASCADE
# OpenCV'nin varsayılan yüz tanıma modelini yüklüyoruz
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
emotions = {0: 'Kizgin', 1: 'Igrenme', 2: 'Korku', 3: 'Mutlu', 4: 'Uzgun', 5: 'Saskin', 6: 'Dogal'}

# 3. KAMERAYI AÇ (Real-Time Stream)
cap = cv2.VideoCapture(0) # 0, varsayılan web kamerasını temsil eder

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Yüz tespiti için görüntüyü gri tonlamaya çevir
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Yüzü dikdörtgen içine al
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Sadece yüz bölgesini kes
        roi_color = frame[y:y+h, x:x+w]
        
        # Modeli beslemek için ön işleme (Preprocessing)
        roi_rgb = cv2.cvtColor(roi_color, cv2.COLOR_BGR2RGB)
        pixels = cv2.resize(roi_rgb, (224, 224))
        pixels = torch.from_numpy(pixels).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        
        # Tahmin yap
        with torch.no_grad():
            outputs = model(pixels)
            prob = torch.nn.functional.softmax(outputs, dim=1)
            conf, pred = torch.max(prob, 1)
            
        emotion_label = f"{emotions[pred.item()]} ({conf.item()*100:.1f}%)"
        
        # Sonucu ekrana yazdır
        cv2.putText(frame, emotion_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Kamerayı ekranda göster
    cv2.imshow('Real-Time FER (Cikis icin Q ya basin)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()