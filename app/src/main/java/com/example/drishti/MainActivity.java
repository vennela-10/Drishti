package com.example.drishti;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.graphics.YuvImage;
import android.media.Image;
import android.os.Build;
import android.os.Bundle;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.speech.tts.TextToSpeech;
import android.util.Log;
import android.util.Size;
import android.view.View;
import android.widget.Button;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.OptIn;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ExperimentalGetImage;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import com.google.common.util.concurrent.ListenableFuture;

import org.tensorflow.lite.Interpreter;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final String TAG = "DRISHTI_DETECTION";

    // Teachable Machine image models are usually 224x224
    private static final int IMAGE_SIZE = 224;

    // For Teachable Machine floating models (MobileNet-based), normalize to [-1, 1]
    private static final float IMAGE_MEAN = 127.5f;
    private static final float IMAGE_STD = 127.5f;

    private PreviewView previewView;
    private Button btnStart;

    private ExecutorService cameraExecutor;

    private Interpreter tflite;
    private final List<String> labels = new ArrayList<>();

    private TextToSpeech tts;

    private static final int CAMERA_PERMISSION = 100;

    private boolean started = false;
    private long lastSpoken = 0;

    // ================= onCreate =================

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        previewView = findViewById(R.id.previewView);
        btnStart = findViewById(R.id.btnStart);

        cameraExecutor = Executors.newSingleThreadExecutor();

        initTTS();
        loadModel();
        loadLabels();

        btnStart.setOnClickListener(v -> {
            if (!started) {
                started = true;

                vibrate();
                speak("Start detection");

                btnStart.setEnabled(false);

                checkPermission();
            }
        });
    }

    // ================= Permission =================

    private void checkPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {

            ActivityCompat.requestPermissions(
                    this,
                    new String[]{Manifest.permission.CAMERA},
                    CAMERA_PERMISSION
            );
        } else {
            startCamera();
        }
    }

    // ================= TTS =================

    private void initTTS() {
        tts = new TextToSpeech(this, status -> {
            if (status == TextToSpeech.SUCCESS) {
                tts.setLanguage(Locale.US);
            }
        });
    }

    private void speak(String text) {
        long now = System.currentTimeMillis();

        // Prevent speaking too frequently
        if (now - lastSpoken < 3000) return;

        lastSpoken = now;

        if (tts != null) {
            tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, null);
        }
    }

    // ================= Vibrate =================

    private void vibrate() {
        Vibrator vibrator = (Vibrator) getSystemService(VIBRATOR_SERVICE);

        if (vibrator != null) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                vibrator.vibrate(
                        VibrationEffect.createOneShot(
                                200,
                                VibrationEffect.DEFAULT_AMPLITUDE
                        )
                );
            } else {
                vibrator.vibrate(200);
            }
        }
    }

    // ================= Model =================

    private void loadModel() {
        try {
            MappedByteBuffer buffer = loadModelFile();
            tflite = new Interpreter(buffer);

            Log.d(TAG, "TensorFlow Lite Model Loaded Successfully");

            // Optional debug logs
            int[] inShape = tflite.getInputTensor(0).shape();   // e.g., [1,224,224,3]
            int[] outShape = tflite.getOutputTensor(0).shape(); // e.g., [1,numClasses]
            Log.d(TAG, "Input shape: " + java.util.Arrays.toString(inShape));
            Log.d(TAG, "Output shape: " + java.util.Arrays.toString(outShape));

        } catch (Exception e) {
            Log.e(TAG, "Model Load Failed", e);
            Toast.makeText(this, "Model load failed", Toast.LENGTH_LONG).show();
        }
    }

    private MappedByteBuffer loadModelFile() throws IOException {
        FileInputStream input =
                new FileInputStream(
                        getAssets()
                                .openFd("model.tflite")
                                .getFileDescriptor());

        FileChannel channel = input.getChannel();

        long start =
                getAssets()
                        .openFd("model.tflite")
                        .getStartOffset();

        long length =
                getAssets()
                        .openFd("model.tflite")
                        .getDeclaredLength();

        return channel.map(
                FileChannel.MapMode.READ_ONLY,
                start,
                length
        );
    }

    private void loadLabels() {
        try {
            BufferedReader reader =
                    new BufferedReader(
                            new InputStreamReader(
                                    getAssets().open("labels.txt")));

            String line;
            while ((line = reader.readLine()) != null) {
                labels.add(line.trim());
            }

            reader.close();
            Log.d(TAG, "Labels loaded: " + labels.size());

        } catch (Exception e) {
            Log.e(TAG, "Failed to load labels", e);
        }
    }

    // ================= Camera =================

    @OptIn(markerClass = ExperimentalGetImage.class)
    private void startCamera() {
        runOnUiThread(() -> btnStart.setVisibility(View.GONE));

        ListenableFuture<ProcessCameraProvider> future =
                ProcessCameraProvider.getInstance(this);

        future.addListener(() -> {
            try {
                ProcessCameraProvider provider = future.get();

                Preview preview = new Preview.Builder().build();
                preview.setSurfaceProvider(previewView.getSurfaceProvider());

                ImageAnalysis analysis =
                        new ImageAnalysis.Builder()
                                .setTargetResolution(new Size(IMAGE_SIZE, IMAGE_SIZE))
                                .setBackpressureStrategy(
                                        ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                                .build();

                analysis.setAnalyzer(cameraExecutor, this::analyzeImage);

                provider.unbindAll();

                provider.bindToLifecycle(
                        this,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        analysis
                );

            } catch (Exception e) {
                Log.e(TAG, "Camera start failed", e);
            }
        }, ContextCompat.getMainExecutor(this));
    }

    // ================= Analyze =================

    @ExperimentalGetImage
    private void analyzeImage(ImageProxy proxy) {
        Image image = proxy.getImage();

        if (image == null || tflite == null || labels.isEmpty()) {
            proxy.close();
            return;
        }

        Bitmap bitmap = yuvToBitmap(image);

        if (bitmap == null) {
            proxy.close();
            return;
        }

        Bitmap resized = Bitmap.createScaledBitmap(bitmap, IMAGE_SIZE, IMAGE_SIZE, true);

        // FLOATING MODEL INPUT: float[1][224][224][3]
        float[][][][] input = new float[1][IMAGE_SIZE][IMAGE_SIZE][3];

        for (int y = 0; y < IMAGE_SIZE; y++) {
            for (int x = 0; x < IMAGE_SIZE; x++) {
                int px = resized.getPixel(x, y);

                float r = (px >> 16) & 0xFF;
                float g = (px >> 8) & 0xFF;
                float b = px & 0xFF;

                // Normalize to [-1, 1] for Teachable Machine MobileNet-style models
                input[0][y][x][0] = (r - IMAGE_MEAN) / IMAGE_STD;
                input[0][y][x][1] = (g - IMAGE_MEAN) / IMAGE_STD;
                input[0][y][x][2] = (b - IMAGE_MEAN) / IMAGE_STD;
            }
        }

        int outputSize = tflite.getOutputTensor(0).shape()[1];

        // FLOATING MODEL OUTPUT: float[1][numClasses]
        float[][] output = new float[1][outputSize];

        try {
            tflite.run(input, output);

            int max = 0;
            for (int i = 1; i < outputSize; i++) {
                if (output[0][i] > output[0][max]) {
                    max = i;
                }
            }

            String detectedLabel = (max < labels.size()) ? labels.get(max) : "Unknown";
            float confidence = output[0][max];

            Log.d(TAG, "Detection Result: " + detectedLabel + " | Confidence: " + confidence);

            // Optional threshold (avoid speaking low-confidence predictions)
            if (confidence >= 0.70f) {
                speak("This is " + detectedLabel);
            }

        } catch (Exception e) {
            Log.e(TAG, "Detection Error: " + e.getMessage(), e);
        }

        proxy.close();
    }

    // ================= YUV to Bitmap =================

    private Bitmap yuvToBitmap(Image image) {
        try {
            ByteArrayOutputStream out = new ByteArrayOutputStream();

            byte[] y = new byte[image.getPlanes()[0].getBuffer().remaining()];
            byte[] u = new byte[image.getPlanes()[1].getBuffer().remaining()];
            byte[] v = new byte[image.getPlanes()[2].getBuffer().remaining()];

            image.getPlanes()[0].getBuffer().get(y);
            image.getPlanes()[1].getBuffer().get(u);
            image.getPlanes()[2].getBuffer().get(v);

            byte[] nv21 = new byte[y.length + u.length + v.length];

            System.arraycopy(y, 0, nv21, 0, y.length);
            System.arraycopy(v, 0, nv21, y.length, v.length);
            System.arraycopy(u, 0, nv21, y.length + v.length, u.length);

            YuvImage yuv =
                    new YuvImage(
                            nv21,
                            ImageFormat.NV21,
                            image.getWidth(),
                            image.getHeight(),
                            null);

            yuv.compressToJpeg(
                    new Rect(0, 0, image.getWidth(), image.getHeight()),
                    90,
                    out
            );

            byte[] bytes = out.toByteArray();

            return android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.length);

        } catch (Exception e) {
            Log.e(TAG, "YUV to Bitmap conversion failed", e);
            return null;
        }
    }

    // ================= Permission Result =================

    @Override
    public void onRequestPermissionsResult(
            int code,
            @NonNull String[] p,
            @NonNull int[] r) {

        super.onRequestPermissionsResult(code, p, r);

        if (code == CAMERA_PERMISSION &&
                r.length > 0 &&
                r[0] == PackageManager.PERMISSION_GRANTED) {

            startCamera();

        } else {
            Toast.makeText(this, "Camera permission required", Toast.LENGTH_LONG).show();
        }
    }

    // ================= Cleanup =================

    @Override
    protected void onDestroy() {
        if (tts != null) {
            tts.stop();
            tts.shutdown();
        }

        if (cameraExecutor != null) {
            cameraExecutor.shutdown();
        }

        if (tflite != null) {
            tflite.close();
        }

        super.onDestroy();
    }
}