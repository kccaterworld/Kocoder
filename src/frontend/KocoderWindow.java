package frontend;

import javax.swing.*;

public class KocoderWindow extends JFrame {
    private JLabel videoLabel;

    KocoderWindow() {
        super("Kocoder Project");
        this.addWindowListener(new java.awt.event.WindowAdapter() {
            @Override public void windowClosing(java.awt.event.WindowEvent e) {
                System.out.println("Exiting Krocessing...");
                System.exit(0);
            }
        });
        this.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        this.setSize(800, 600);
        videoLabel = new JLabel();
        this.add(videoLabel);
        this.setVisible(false);
    }

    public void setVisible(boolean visible) {
        this.setVisible(visible);
    }

    public void sendData(byte[] video, byte[] audio) {
        // Convert byte array to an image and set it to videoLabel
        // This is a placeholder; actual implementation would depend on the image format
        // For example, if it's RGB data, you could create a BufferedImage and set it as an icon
    }
}