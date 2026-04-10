# Kocoder Project Plan

Below is a complete guide to building a high-performance, local application using Java for the UI and Python for video processing.

## Architecture Overview

To avoid internet or slow network protocols, we use Memory-Mapped Files (mmap). Both Java and Python map the same file on your disk directly into your RAM. When Java writes pixels to this memory, Python sees them instantly with zero network overhead.

------------------------------

## High-Performance Video Pipeline: Java UI + Python Logic## Step 1: Setup a Shared Memory File

First, create a placeholder file on your local disk that will act as the "shared RAM." A standard 720p frame (1280x720) in RGB requires roughly 2.76 MB.

### Step 1: Create a 4MB file (room for metadata + 720p frame)

```bash
head -c 4194304 /dev/zero > shared_video.dat
```

------------------------------

## Step 2: Python Video Processor

The Python script will "attach" to the file and wait for Java to write data. We use [NumPy](https://numpy.org/) to treat the shared memory as a live image array.

```python
import mmapimport numpy as npimport cv2import time
def process_video():
    with open("shared_video.dat", "r+b") as f:
        # Map the file into memory
        mm = mmap.mmap(f.fileno(), 0)
        
        while True:
            # 1. Read raw bytes from Java (Offset 0)
            # Assuming 1280x720 RGB frame
            frame_data = np.frombuffer(mm, dtype=np.uint8, count=1280*720*3)
            frame = frame_data.reshape((720, 1280, 3))

            # 2. MANIPULATE: Example - Convert to Grayscale
            processed_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2RGB)

            # 3. Write back to shared memory (Offset 3MB to avoid overlap)
            mm.seek(3145728) # Seek to 3MB mark
            mm.write(processed_frame.tobytes())
            mm.seek(0)
            
            time.sleep(0.01) # Small delay to save CPU

process_video()
```

------------------------------

## Step 3: Java Front End (User Input/Output)

In Java, we use [FileChannel](https://docs.oracle.com/javase/8/docs/api/java/nio/channels/FileChannel.html) to map the same file. This allows Java to "paint" frames from the webcam directly into Python's reach.
VideoApp.java (Conceptual)

```java
import java.io.RandomAccessFile;import java.nio.MappedByteBuffer;import java.nio.channels.FileChannel;
public class VideoApp {
    public void startApp() throws Exception {
        RandomAccessFile memoryFile = new RandomAccessFile("shared_video.dat", "rw");
        MappedByteBuffer buffer = memoryFile.getChannel()
            .map(FileChannel.MapMode.READ_WRITE, 0, 4194304);

        // 1. Launch Python in the background
        new ProcessBuilder("python", "processor.py").start();

        // 2. Main UI Loop
        while (true) {
            byte[] webcamFrame = captureFromWebcam(); // Use a lib like Sarxos
            
            // 3. WRITE to Python
            buffer.position(0);
            buffer.put(webcamFrame);

            // 4. READ from Python (at the 3MB offset)
            byte[] processedData = new byte[1280 * 720 * 3];
            buffer.position(3145728);
            buffer.get(processedData);

            // 5. Display in JavaFX or Swing
            updateUI(processedData);
        }
    }
}
```

------------------------------

## Step 4: Managing Synchronization

Since both programs are "racing" to the same memory, you need a way to tell Python when a new frame is ready.

   1. Semaphores/Flags: Reserve the first byte of the shared memory as a "flag" (0 = Java writing, 1 = Python processing).
   2. Simple Lock: Have Python wait until the first byte changes before it starts a new processing cycle.

## Summary of Performance Benefits

* No Overhead: Data stays in RAM; it never touches the physical hard drive after the initial mapping.
* Language-Agnostic: Python handles the "heavy lifting" of AI/CV, while Java provides a native, responsive UI.
* Offline: Works completely air-gapped with no port-forwarding or firewall issues. [2, 10, 11]
