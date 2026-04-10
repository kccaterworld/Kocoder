package frontend;

public class App {
    public static void main(String[] args) {
        KocoderWindow window = new KocoderWindow();
        window.setVisible(true);
        try {
            VideoCapture.startApp(window);
        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}
