#from jetson_inference import detectNet
#from jetson_utils import videoSource, videoOutput
import jetson.inference
import jetson.utils


net = jetson.inference.detectNet("ssd-mobilenet-v2", threshold=0.5)
camera = jetson.utils.videoSource("/home/nvidia/Downloads/Lion-species-hero-c-George-Logan.jpg") # '/dev/video0' for V4L2 "/home/test.jpg"
display = jetson.utils.videoOutput("/home/nvidia/Downloads/Lion-species-hero-c-George-Logan2.jpg") # 'my_video.mp4' for file

while display.IsStreaming():
 
 img = camera.Capture()

 if img is None: # capture timeout
  continue

 detections = net.Detect(img)
 print(detections)

 display.Render(img)
 display.SetStatus("Object Detection | Network {:.0f} FPS".format(net.GetNetworkFPS()))
