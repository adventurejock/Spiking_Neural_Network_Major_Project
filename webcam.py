import cv2
import torch
import torchvision.transforms as transforms
from mlp_model import build_mlp
from cnn_model import build_cnn
from snn_model import build_snn
from fvcore.nn import FlopCountAnalysis
from tabulate import tabulate
from PIL import Image
import numpy as np
import time
import os
from collections import deque

MAC_ENERGY = 4.6e-12
ACC_ENERGY = 0.9e-12

# ---------- Load models ----------
mlp = build_mlp()
mlp.load_state_dict(torch.load("mlp.pth"))
mlp.eval()

cnn = build_cnn()
cnn.load_state_dict(torch.load("cnn.pth"))
cnn.eval()

snn = build_snn()
snn.load_state_dict(torch.load("snn.pth"))
snn.eval()

# ---------- Transform ----------
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# ---------- Prediction smoothing buffers ----------
mlp_buffer = deque(maxlen=5)
cnn_buffer = deque(maxlen=5)
snn_buffer = deque(maxlen=5)

def smooth_prediction(buffer, new_pred):
    buffer.append(new_pred)
    return max(set(buffer), key=buffer.count)

cap = cv2.VideoCapture(0)
snapshot_interval = 5
last_snapshot_time = time.time()

os.makedirs("snapshots", exist_ok=True)

print("\nPress 'q' to quit.")

# ---------- Improved preprocessing ----------
def preprocess(gray):

    # strong blur removes noise
    blur = cv2.GaussianBlur(gray,(7,7),0)

    # adaptive threshold
    thresh = cv2.adaptiveThreshold(
        blur,255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,11,2
    )

    # remove noise
    kernel = np.ones((3,3),np.uint8)
    thresh = cv2.morphologyEx(thresh,cv2.MORPH_OPEN,kernel)

    # find digit contour
    contours,_ = cv2.findContours(
        thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours)==0:
        return None

    c=max(contours,key=cv2.contourArea)

    if cv2.contourArea(c)<200:
        return None

    x,y,w,h=cv2.boundingRect(c)
    digit=thresh[y:y+h,x:x+w]

    # keep aspect ratio
    if h>w:
        pad=(h-w)//2
        digit=cv2.copyMakeBorder(digit,0,0,pad,pad,cv2.BORDER_CONSTANT,value=0)
    else:
        pad=(w-h)//2
        digit=cv2.copyMakeBorder(digit,pad,pad,0,0,cv2.BORDER_CONSTANT,value=0)

    # resize to MNIST size
    digit=cv2.resize(digit,(20,20))

    # pad to 28x28
    digit=cv2.copyMakeBorder(digit,4,4,4,4,cv2.BORDER_CONSTANT,value=0)

    # center via center of mass
    moments=cv2.moments(digit)
    if moments["m00"]!=0:
        cx=int(moments["m10"]/moments["m00"])
        cy=int(moments["m01"]/moments["m00"])
        shiftx=14-cx
        shifty=14-cy
        M=np.float32([[1,0,shiftx],[0,1,shifty]])
        digit=cv2.warpAffine(digit,M,(28,28))

    return digit
# ---------- Main loop ----------
while True:

    ret,frame=cap.read()
    if not ret:
        break

    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    digit=preprocess(gray)

    current_time=time.time()

    if digit is not None and current_time-last_snapshot_time>=snapshot_interval:

        last_snapshot_time=current_time

        img=Image.fromarray(digit)
        img=transform(img).unsqueeze(0)

        results=[]

        # ---------- MLP ----------
        start=time.time()
        with torch.no_grad():
            output=mlp(img)
            probs=torch.softmax(output,dim=1)
            conf,pred=torch.max(probs,1)
            pred=smooth_prediction(mlp_buffer,pred.item())
        end=time.time()

        flops=FlopCountAnalysis(mlp,img).total()
        energy=flops*MAC_ENERGY

        results.append(["MLP",pred,f"{conf.item()*100:.2f}%",f"{flops/1e6:.2f}M",f"{(end-start)*1000:.2f} ms",f"{energy:.2e} J"])

        # ---------- CNN ----------
        start=time.time()
        with torch.no_grad():
            output=cnn(img)
            probs=torch.softmax(output,dim=1)
            conf,pred=torch.max(probs,1)
            pred=smooth_prediction(cnn_buffer,pred.item())
        end=time.time()

        flops=FlopCountAnalysis(cnn,img).total()
        energy=flops*MAC_ENERGY

        results.append(["CNN",pred,f"{conf.item()*100:.2f}%",f"{flops/1e6:.2f}M",f"{(end-start)*1000:.2f} ms",f"{energy:.2e} J"])

        # ---------- SNN ----------
        start=time.time()
        with torch.no_grad():
            output=snn(img)
            if isinstance(output,tuple):
                spikes=output[1].item()
                output=output[0]
            else:
                spikes=1000

            probs=torch.softmax(output,dim=1)
            conf,pred=torch.max(probs,1)
            pred=smooth_prediction(snn_buffer,pred.item())
        end=time.time()

        energy=spikes*ACC_ENERGY

        results.append(["SNN",pred,f"{conf.item()*100:.2f}%","Spike-based",f"{(end-start)*1000:.2f} ms",f"{energy:.2e} J"])

        print("\n--- Snapshot Prediction ---")
        print(tabulate(results,headers=["Model","Prediction","Confidence","Operations","Time","Energy"]))

        cv2.imshow("Processed Digit",digit)

    cv2.imshow("Webcam",gray)

    if cv2.waitKey(1)&0xFF==ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
