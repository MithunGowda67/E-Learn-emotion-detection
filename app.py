import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import datetime
from threading import Thread, Lock
import time
from flask import Flask, Response, render_template_string, jsonify
import os
from flask_cors import CORS

# Ensure these files are in the same directory as this script or provide full paths
FACE_CASCADE_PATH = 'haarcascade_frontalface_default.xml'
EMOTION_MODEL_PATH = 'model.h5'

# Initialize Flask app
app = Flask(__name__)
CORS(app) # This will enable CORS for all routes by default

# Global variables for video streaming and emotion data
frame_lock = Lock()
last_frame = np.zeros((480, 640, 3), dtype=np.uint8)
current_emotion = "Neutral" # Default emotion

# Define the model architecture. This must match the architecture of the saved model.
def build_emotion_model(input_shape=(48, 48, 1), num_classes=7):
    model = Sequential()
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape))
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Flatten())
    model.add(Dense(1024, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    return model

# --- Placeholder Training Function ---
def train_and_save_model():
    """
    WARNING: This is a placeholder training function.
    It uses DUMMY, RANDOM DATA and runs for only 1 EPOCH.
    The resulting model.h5 will NOT be accurate for emotion detection.
    For a real application, you MUST train your model offline
    with a proper dataset (e.g., FER2013) and save it.
    Training within a live web app is highly discouraged due to performance.
    """
    print("\n--- Starting placeholder model training (DUMMY DATA) ---")
    print("This will create a model.h5 file if it doesn't exist.")

    # Model parameters
    num_classes = 7
    img_rows, img_cols = 48, 48
    input_shape = (img_rows, img_cols, 1)

    # Build the model
    emotion_model_instance = build_emotion_model(input_shape, num_classes)
    emotion_model_instance.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

    # Create dummy data for demonstration (random images and labels)
    num_samples = 100
    x_train = np.random.rand(num_samples, img_rows, img_cols, 1).astype('float32') * 255.0
    y_train = tf.keras.utils.to_categorical(np.random.randint(0, num_classes, num_samples), num_classes)

    # Use ImageDataGenerator for consistency, even with dummy data
    datagen = ImageDataGenerator(rescale=1./255) # Simple rescaling

    # Train the model (very brief for demonstration)
    print(f"Training dummy model for 1 epoch on {num_samples} samples...")
    emotion_model_instance.fit(
        datagen.flow(x_train, y_train, batch_size=32),
        steps_per_epoch=len(x_train) // 32,
        epochs=1, # Only 1 epoch for quick demonstration
        verbose=1
    )

    # Save the trained model
    emotion_model_instance.save(EMOTION_MODEL_PATH)
    print(f"Placeholder model saved to {EMOTION_MODEL_PATH}")
    print("--- Placeholder training finished ---\n")
    return emotion_model_instance

# --- Model and Cascade Loading Logic ---
emotion_model = None
face_cascade = None # Initialize face_cascade here

if not os.path.exists(EMOTION_MODEL_PATH):
    print(f"'{EMOTION_MODEL_PATH}' not found. Initiating placeholder training...")
    emotion_model = train_and_save_model()
else:
    try:
        emotion_model = build_emotion_model()
        emotion_model.load_weights(EMOTION_MODEL_PATH)
        print(f"Emotion model loaded successfully from {EMOTION_MODEL_PATH}.")
    except Exception as e:
        print(f"Error loading model from {EMOTION_MODEL_PATH}: {e}")
        print("Attempting to re-train and save a placeholder model...")
        emotion_model = train_and_save_model() # Re-train if loading failed

if emotion_model is None:
    print("FATAL ERROR: Emotion model could not be loaded or trained. Exiting.")
    exit()

try:
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    if face_cascade.empty():
        raise IOError(f"Could not load face cascade from {FACE_CASCADE_PATH}")
    print(f"Face cascade loaded successfully from {FACE_CASCADE_PATH}.")
except Exception as e:
    print(f"FATAL ERROR: Error loading face cascade: {e}. Exiting.")
    exit()


cv2.ocl.setUseOpenCL(False) # Disable OpenCL for consistency/stability

emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}


''' Class for handling webcam video streaming in a separate thread '''
class WebcamVideoStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not self.stream.isOpened():
            print(f"Error: Could not open video stream from source {src}. Check if webcam is available.")
            self.stream = None # Mark stream as invalid
            self.grabbed = False
            self.frame = None
            self.stopped = True
            return

        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
        print(f"Webcam stream initialized from source {src}.")

    def start(self):
        # Start the thread to read frames from the video stream
        if self.stream:
            Thread(target=self.update, args=()).start()
        return self

    def update(self):
        # Keep looping infinitely until the thread is stopped
        while True:
            if self.stopped:
                break # Exit loop if thread is stopped
            if self.stream:
                (grabbed, frame) = self.stream.read()
                if grabbed:
                    self.grabbed = grabbed
                    self.frame = frame
                else:
                    print("Warning: Could not grab frame. Stream might be disconnected.")
                    self.stop() # Stop if frames can't be grabbed
            else:
                time.sleep(0.1) # Wait a bit if stream isn't open
        print("Webcam stream update thread stopped.")


    def read(self):
        # Return the frame most recently read
        return self.frame

    def stop(self):
        # Indicate that the thread should be stopped and release resources
        self.stopped = True
        if self.stream:
            self.stream.release()
        print("Webcam stream stopped and released.")


''' Class for reading video stream, generating prediction and updating global emotion '''
class VideoCamera:
    # <--- MODIFIED: Accept face_cascade and emotion_model in constructor --->
    def __init__(self, face_cascade_obj, emotion_model_obj):
        self.face_cascade = face_cascade_obj # Store as instance variable
        self.emotion_model = emotion_model_obj # Store as instance variable
        self.vs = WebcamVideoStream(src=0).start()
        if not self.vs.stream: # Check if stream initialization failed
            print("VideoCamera: Webcam stream could not be started. Exiting.")
            exit()
        time.sleep(1.0) # Allow camera to warm up

    def __del__(self):
        self.vs.stop()

    def get_frame(self):
        global last_frame
        global current_emotion

        frame = self.vs.read()
        if frame is None:
            return None, None # Return None if no frame is available

        frame = cv2.resize(frame, (640, 480)) # Adjusted to common display size
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces using the instance variable
        # <--- MODIFIED: Use self.face_cascade --->
        face_rects = self.face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        detected_emotion = "Neutral" # Default if no face found

        for (x, y, w, h) in face_rects:
            cv2.rectangle(frame, (x, y-50), (x+w, y+h+10), (0, 255, 0), 2)
            roi_gray_frame = gray_frame[y:y + h, x:x + w]

            # Ensure ROI is valid before resizing
            if roi_gray_frame.size == 0:
                continue

            try:
                # Resize to 48x48 and expand dimensions for model prediction
                # Normalize pixel values to [0, 1] as models typically expect this
                cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray_frame, (48, 48)), -1), 0) / 255.0

                # Predict emotion using the instance variable
                # <--- MODIFIED: Use self.emotion_model --->
                prediction = self.emotion_model.predict(cropped_img)
                maxindex = int(np.argmax(prediction))
                detected_emotion = emotion_dict[maxindex]

                # Display emotion on frame
                cv2.putText(frame, detected_emotion, (x+20, y-60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            except Exception as e:
                print(f"Error during emotion prediction: {e}")
                detected_emotion = "Error" # Indicate error state


        # Update global frame and emotion in a thread-safe manner
        with frame_lock:
            last_frame = frame.copy()
            current_emotion = detected_emotion

        # Encode frame for MJPEG stream
        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes(), detected_emotion


# Initialize VideoCamera only after model and cascade are ready
# <--- MODIFIED: Pass face_cascade and emotion_model to VideoCamera --->
camera = VideoCamera(face_cascade, emotion_model)

def generate_frames():
    """Generates MJPEG video frames for streaming."""
    while True:
        frame_bytes, _ = camera.get_frame()
        if frame_bytes:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            time.sleep(0.05) # Wait a bit if no frame is ready

@app.route('/video_feed')
def video_feed():
    """Route to stream video feed."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/emotion_data')
def emotion_data():
    """Route to get current detected emotion as JSON."""
    global current_emotion
    with frame_lock:
        emotion_to_send = current_emotion
    return jsonify({'emotion': emotion_to_send, 'timestamp': datetime.datetime.now().isoformat()})

@app.route('/')
def index():
    """Main route to serve the HTML frontend."""
    # The actual HTML is served from the index.html file in the same directory.
    # This return statement is just a placeholder if you run app.py directly
    # and don't have index.html served separately.
    # In your setup, you would open the index.html file in your browser directly.
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Emotion Detection Backend Status</title>
    </head>
    <body>
        <h1>Flask Backend Running</h1>
        <p>This is the backend for emotion detection. Open 'index.html' in your browser for the full dashboard.</p>
        <p>Ensure your webcam is accessible and 'haarcascade_frontalface_default.xml' and 'model.h5' (even placeholder) are in the same directory.</p>
    </body>
    </html>
    """

if __name__ == '__main__':
    # It's crucial to handle model loading outside the main Flask thread
    # and ensure it's loaded only once.
    # The camera object starts its thread when initialized.
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True) # Set debug=False for production
