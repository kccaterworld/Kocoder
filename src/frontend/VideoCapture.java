package frontend;

import javax.sound.sampled.*;
import java.io.RandomAccessFile;
import java.nio.*;
import java.nio.channels.FileChannel;
// Download JavaCV and OpenCV dependencies
import org.bytedeco.javacv.*;
import org.bytedeco.javacpp.*;

public class VideoCapture {
    public static void startApp(KocoderWindow window) throws Exception {
        RandomAccessFile vidMemoryFile = new RandomAccessFile("../../dev/shared_video.dat", "rw");
        MappedByteBuffer videoBuffer = vidMemoryFile.getChannel()
            .map(FileChannel.MapMode.READ_WRITE, 0, 4194304);
        
        RandomAccessFile audioMemoryFile = new RandomAccessFile("../../dev/shared_audio.dat", "rw");
        MappedByteBuffer audioBuffer = audioMemoryFile.getChannel()
            .map(FileChannel.MapMode.READ_WRITE, 0, 1048576);

        OpenCVFrameGrabber grabber = new OpenCVFrameGrabber(0);
        grabber.setImageWidth(1280);
        grabber.setImageHeight(720);
        grabber.start();

        AudioFormat format = new AudioFormat(44100, 16, 1, true, true);
        TargetDataLine line = (TargetDataLine) AudioSystem.getLine(new DataLine.Info(TargetDataLine.class, format));
        line.open(format);
        line.start();
        byte[] audioBytes = new byte[1024];

        // 1. Launch Python in the background
        new ProcessBuilder("python", "processor.py").start();

        // 2. Main UI Loop
        while (true) {
            Frame videoFrame = grabber.grab();
            if (videoFrame != null && videoFrame.image != null) {
                // Get direct pointer to video data and write to Offset 0
                ByteBuffer videoData = ((BytePointer)videoFrame.image[0]).asByteBuffer();
                videoBuffer.position(0);
                videoBuffer.put(videoData);
            }

            // 3. WRITE to Python
            videoBuffer.position(0);
            videoBuffer.put(videoFrame.image[0].
                position(0).limit(videoFrame.image[0].capacity()).asByteBuffer());

            int bytesRead = line.read(audioBytes, 0, audioBytes.length);
            if (bytesRead > 0) {
                // Write audio to Offset 2.7MB (leaving room after video)
                audioBuffer.position(2831155); 
                audioBuffer.put(audioBytes, 0, bytesRead);
            }

            // 4. READ from Python (at the 3MB offset)
            byte[] processedVideo = new byte[1280 * 720 * 3];
            byte[] processedAudio = new byte[1024];

            // 5. Display in JavaFX or Swing
            window.sendData(processedVideo, processedAudio);
        }
    }
}