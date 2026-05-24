@file:SuppressLint("SetTextI18n")

package com.nejiwwkr.clarity

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.util.Base64
import android.util.Log
import android.view.View
import android.view.accessibility.AccessibilityManager
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView.ImplementationMode.COMPATIBLE
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.lifecycleScope
import com.nejiwwkr.clarity.RecognitionActivity.Companion.PERMISSION_REQUEST_RECORD_AUDIO
import com.nejiwwkr.clarity.databinding.ActivityMainBinding
import com.nejiwwkr.clarity.service.QwenApiService
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import okio.IOException
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding

    private var imageCapture: ImageCapture? = null
    private lateinit var cameraExecutor: ExecutorService

    private lateinit var qwenApiService: QwenApiService

    private var capturing = false
    private var isProcessing = false  // 是否正在处理（拍照/推理中）

    // Vosk 语音识别相关
    private var voskModel: Model? = null
    private var recognizer: Recognizer? = null
    private var recordingThread: Thread? = null
    private var isListening = false

    private var isSpeaking = false

    // 静音检测
    private var lastSpeechTime = 0L
    private var silenceCheckJob: Job? = null
    private val silenceTimeout = 500L  // 2秒静音触发
    private val sampleRate = 16000

    // 当前识别的完整文本
    private val currentPromptBuilder = StringBuilder()

    private var tts: TextToSpeech? = null

    // 权限请求
    private val requestCameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            startCamera()
        } else {
            Toast.makeText(this, "需要相机权限才能使用", Toast.LENGTH_SHORT).show()
            finish()
        }
    }

    private val requestAudioPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (!isGranted) {
            Toast.makeText(this, "需要录音权限才能使用语音唤醒", Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        enableEdgeToEdge()
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        initViews()
        initTTS()
        qwenApiService = QwenApiService()
        checkPermissions()
        initVosk()
    }

    private fun initTTS() {
        tts = TextToSpeech(this)  { status ->
            // 状态码，成功返回 SUCCESS，其他错误返回其他值
            // 可以根据返回的状态码进行错误处理
            if (status == TextToSpeech.SUCCESS) {
                // 初始化成功，设置语言，这里以中文为例
                // 你可以使用 Locale.CHINA (简体中文), Locale.US (美式英语) 等
                val result = tts?.setLanguage(Locale.CHINA)

                if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                    // 如果系统不支持或不包含当前语言的数据包
                    Log.e("TTS", "当前语言 (中文) 不被支持或数据缺失")
                    // 你可以在此处提示用户下载语言包
                } else {
                    // 语言设置成功，可以进一步配置语音参数（可选）
                    // 设置音调：1.0 是正常值，范围在 0.5 到 2.0 之间 [citation:1]
                    tts?.setPitch(1.0f)
                    // 设置语速：1.0 是正常值，范围在 0.5 到 4.0 之间 [citation:1]
                    tts?.setSpeechRate(1.0f)
                    Log.i("TTS", "TTS 引擎初始化成功，已准备就绪")
                }
            } else {
                // 初始化失败
                Log.e("TTS", "TTS 引擎初始化失败，错误代码: $status")
            }
        }
    }

    private fun speakOut(text: String) {
        if (!(getSystemService(ACCESSIBILITY_SERVICE) as AccessibilityManager).isTouchExplorationEnabled)
            tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, null)
    }

    private fun initViews() {
        binding.buttonCapture.setOnClickListener {
            capturing = !capturing
            if (capturing) {
                startListening()
                binding.buttonCapture.text = "聆听中..."
                binding.textStatus.text = "请说话，2秒静音后自动分析"
            } else {
                stopListening()
                binding.buttonCapture.text = "开始语音唤醒"
                binding.textStatus.text = "已停止"
            }
        }

        cameraExecutor = Executors.newSingleThreadExecutor()
    }

    private fun startListening() {
        if (isSpeaking) {
            Log.d(TAG, "正在播报，暂不启动聆听")
            return
        }
        if (isListening) return

        // 检查录音权限
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED) {
            requestAudioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
            capturing = false
            binding.buttonCapture.text = "开始语音唤醒"
            return
        }

        if (recognizer == null) {
            Toast.makeText(this, "语音引擎加载中，请稍后...", Toast.LENGTH_SHORT).show()
            capturing = false
            binding.buttonCapture.text = "开始语音唤醒"
            return
        }

        isListening = true
        currentPromptBuilder.clear()
        lastSpeechTime = System.currentTimeMillis()

        // 重置识别器
        recognizer?.reset()

        // 启动录音线程
        startRecordingThread()

        // 启动静音检测
        startSilenceCheck()

        binding.textStatus.text = "正在聆听..."
        binding.previewView.announceForAccessibility("开始聆听，请说话")
    }

    private fun startRecordingThread() {

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED) {
            Toast.makeText(this, "缺少录音权限，无法开始识别", Toast.LENGTH_SHORT).show()
            // 可以选择重新请求权限
            ActivityCompat.requestPermissions(this,
                arrayOf(Manifest.permission.RECORD_AUDIO),
                PERMISSION_REQUEST_RECORD_AUDIO
            )
            return
        }

        recordingThread = Thread {
            try {
                val bufferSize = AudioRecord.getMinBufferSize(sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT)
                val audioBuffer = ByteArray(bufferSize)

                val audioRecord = AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferSize
                )

                if (audioRecord.state != AudioRecord.STATE_INITIALIZED) {
                    runOnUiThread {
                        Toast.makeText(this, "麦克风初始化失败", Toast.LENGTH_SHORT).show()
                        stopListening()
                    }
                    return@Thread
                }

                audioRecord.startRecording()

                while (isListening) {
                    val bytesRead = audioRecord.read(audioBuffer, 0, audioBuffer.size)
                    if (bytesRead > 0) {
                        if (recognizer?.acceptWaveForm(audioBuffer, bytesRead) == true) {
                            // 一句话结束，获取最终结果
                            val resultJson = recognizer?.result
                            val text = parseResultJson(resultJson)
                            if (text.isNotEmpty()) {
                                appendRecognizedText(text)
                            }
                        } else {
                            // 获取部分结果（实时更新）
                            val partialJson = recognizer?.partialResult
                            val partialText = parsePartialJson(partialJson)
                            if (partialText.isNotEmpty()) {
                                runOnUiThread {
                                    binding.textStatus.text = partialText
                                }
                                // 有声音，更新最后说话时间
                                lastSpeechTime = System.currentTimeMillis()
                            }
                        }
                    }
                }

                audioRecord.stop()
                audioRecord.release()
            } catch (e: Exception) {
                Log.e(TAG, "录音线程异常", e)
                runOnUiThread {
                    Toast.makeText(this, "录音出错: ${e.message}", Toast.LENGTH_SHORT).show()
                    stopListening()
                }
            }
        }
        recordingThread?.start()
    }

    private fun appendRecognizedText(text: String) {
        if (currentPromptBuilder.isNotEmpty()) {
            currentPromptBuilder.append(" ")
        }
        currentPromptBuilder.append(text)

        runOnUiThread {
            binding.textStatus.text = currentPromptBuilder
        }

        // 更新最后说话时间
        lastSpeechTime = System.currentTimeMillis()
    }

    private fun startSilenceCheck() {
        silenceCheckJob?.cancel()
        silenceCheckJob = lifecycleScope.launch {
            while (isListening && !isProcessing) {
                delay(500)  // 每500ms检查一次
                val silenceDuration = System.currentTimeMillis() - lastSpeechTime
                if (silenceDuration >= silenceTimeout && currentPromptBuilder.isNotEmpty()) {
                    // 静音超时且有识别内容，触发拍照和分析
                    Log.d(TAG, "静音 ${silenceDuration}ms，触发分析")
                    runOnUiThread {
                        triggerCaptureAndAnalyze()
                    }
                    break
                }
            }
        }
    }

    private fun triggerCaptureAndAnalyze() {
        if (isProcessing) return

        val prompt = currentPromptBuilder.toString()
        if (prompt.isEmpty()) return

        // 停止聆听
        stopListening()

        // 更新UI
        binding.buttonCapture.text = "分析中..."
        binding.textStatus.text = "正在拍照分析..."

        // 执行拍照和分析
        captureAndAnalyze(prompt)
    }

    private fun stopListening() {
        isListening = false
        recordingThread?.join(500)
        recordingThread = null
        silenceCheckJob?.cancel()
        silenceCheckJob = null

        if (!isProcessing) {
            binding.buttonCapture.text = "开始语音唤醒"
            binding.textStatus.text = "已停止"
        }
    }

    private fun parseResultJson(json: String?): String {
        if (json.isNullOrEmpty()) return ""
        return try {
            val obj = JSONObject(json)
            obj.getString("text")
        } catch (e: Exception) {
            ""
        }
    }

    private fun parsePartialJson(json: String?): String {
        if (json.isNullOrEmpty()) return ""
        return try {
            val obj = JSONObject(json)
            obj.getString("partial")
        } catch (e: Exception) {
            ""
        }
    }

    private fun checkPermissions() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED) {
            requestCameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        } else {
            startCamera()
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            try {
                val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()

                val preview = Preview.Builder()
                    .build()
                    .also {
                        it.surfaceProvider = binding.previewView.surfaceProvider
                    }

                imageCapture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()

                val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageCapture)

                Log.d(TAG, "相机启动成功")

            } catch (exc: Exception) {
                Log.e(TAG, "相机启动失败：${exc.message}", exc)
                Toast.makeText(this, "相机初始化失败", Toast.LENGTH_SHORT).show()
            }

        }, ContextCompat.getMainExecutor(this))
    }

    private fun captureAndAnalyze(prompt: String) {
        if (isProcessing) return
        isProcessing = true

        val imageCapture = imageCapture ?: run {
            isProcessing = false
            Toast.makeText(this, "相机未就绪", Toast.LENGTH_SHORT).show()
            return
        }

        val photoFile = File(
            externalMediaDirs.first(),
            SimpleDateFormat("yyyy-MM-dd-HH-mm-ss-SSS", Locale.CHINA)
                .format(System.currentTimeMillis()) + ".jpg"
        )

        val outputOptions = ImageCapture.OutputFileOptions.Builder(photoFile).build()

        setLoading(true)

        imageCapture.takePicture(
            outputOptions,
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                    binding.textStatus.text = "正在分析..."

                    lifecycleScope.launch {
                        try {
                            val base64Image = convertImageToBase64(photoFile.absolutePath)
                            analyzeImage(base64Image, prompt)
                        } catch (e: Exception) {
                            handleError("图片处理失败: ${e.message}")
                        }
                    }
                }

                override fun onError(exc: ImageCaptureException) {
                    handleError("拍照失败: ${exc.message}")
                }
            })
    }

    private suspend fun analyzeImage(base64Image: String, prompt: String) {
        try {
            val result = qwenApiService.analyzeImage(base64Image, prompt)

            setLoading(false)
            isProcessing = false

            binding.textStatus.text = "分析完成"

            // 在播报前停止聆听
            if (capturing) {
                stopListening()  // 先停止录音
            }

            // 标记正在播报
            isSpeaking = true

            // 使用announceForAccessibility播报
            binding.previewView.announceForAccessibility(result)
            speakOut(result)

            // 也可以用Toast，但TalkBack会读Toast
            Toast.makeText(this, result, Toast.LENGTH_LONG).show()

            // 等待播报完成（给足够时间让TalkBack播完）
            delay(estimateSpeechDuration(result))  // 根据结果长度调整

            isSpeaking = false

            // 如果还在capturing模式，重新开始聆听
            if (capturing) {
                delay(500)  // 额外延迟，确保完全安静
                startListening()
                binding.buttonCapture.text = "聆听中..."
            } else {
                binding.buttonCapture.text = "开始语音唤醒"
                binding.textStatus.text = "已停止"
            }
        } catch (e: Exception) {
            handleError("API调用失败: ${e.message}")
        }
    }

    private fun estimateSpeechDuration(text: String): Long {
        // 中文播报速度：大约每秒3-4个字
        val chineseCharCount = text.count { it in '\u4e00'..'\u9fff' }
        val englishWordCount = text.split(" ").size

        // 粗略估算总字符数
        val totalChars = chineseCharCount + englishWordCount

        // 假设语速为每秒3.5个字符
        val seconds = (totalChars / 3.5).toLong()

        // 基础时间2秒 + 计算时间，并加上一些缓冲
        return (2000L + seconds * 1000L).coerceAtMost(30000L) // 最长30秒
    }

    private fun handleError(message: String) {
        setLoading(false)
        isProcessing = false
        Log.e(TAG, message)
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()

        // 恢复聆听
        if (capturing) {
            startListening()
            binding.buttonCapture.text = "聆听中..."
        } else {
            binding.buttonCapture.text = "开始语音唤醒"
            binding.textStatus.text = "已停止"
        }
    }

    private fun initVosk() {
        Thread {
            try {
                val modelPath = copyModelFromAssets()
                if (modelPath != null) {
                    voskModel = Model(modelPath)
                    recognizer = Recognizer(voskModel, sampleRate.toFloat())
                    Log.d(TAG, "Vosk模型加载成功")
                } else {
                    Log.e(TAG, "Vosk模型加载失败")
                    runOnUiThread {
                        Toast.makeText(this, "语音模型加载失败，请检查assets目录", Toast.LENGTH_LONG).show()
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Vosk初始化失败", e)
            }
        }.start()
    }

    private fun copyModelFromAssets(): String? {
        val modelDir = File(getExternalFilesDir(null), "vosk-model-small-cn-0.22")

        if (modelDir.exists()) {
            return modelDir.absolutePath
        }

        return try {
            modelDir.mkdirs()
            copyAssets("vosk-model-small-cn-0.22", modelDir.absolutePath)
            modelDir.absolutePath
        } catch (e: IOException) {
            Log.e(TAG, "复制模型失败", e)
            null
        }
    }

    @Throws(IOException::class)
    private fun copyAssets(path: String, targetPath: String) {
        val files = assets.list(path) ?: return
        val targetDir = File(targetPath)
        if (!targetDir.exists() && !targetDir.mkdirs()) return

        for (fileName in files) {
            val assetFilePath = "$path/$fileName"
            val targetFile = File(targetPath, fileName)

            if (assets.list(assetFilePath)?.isNotEmpty() == true) {
                copyAssets(assetFilePath, targetFile.absolutePath)
            } else {
                assets.open(assetFilePath).use { inputStream ->
                    FileOutputStream(targetFile).use { outputStream ->
                        inputStream.copyTo(outputStream)
                    }
                }
            }
        }
    }

    private fun convertImageToBase64(imagePath: String): String {
        val options = BitmapFactory.Options().apply {
            inSampleSize = 2
        }
        val bitmap = BitmapFactory.decodeFile(imagePath, options)
        val rotatedBitmap = rotateBitmapIfNeeded(bitmap, imagePath)

        val byteArrayOutputStream = ByteArrayOutputStream()
        rotatedBitmap.compress(Bitmap.CompressFormat.JPEG, 80, byteArrayOutputStream)
        val byteArray = byteArrayOutputStream.toByteArray()

        rotatedBitmap.recycle()
        if (bitmap != rotatedBitmap) bitmap.recycle()

        return Base64.encodeToString(byteArray, Base64.NO_WRAP)
    }

    private fun rotateBitmapIfNeeded(bitmap: Bitmap, imagePath: String): Bitmap {
        try {
            val ei = ExifInterface(imagePath)
            val orientation = ei.getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )

            val matrix = Matrix()
            when (orientation) {
                ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
                ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
                ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
                else -> return bitmap
            }

            return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        } catch (e: Exception) {
            return bitmap
        }
    }

    private fun setLoading(isLoading: Boolean) {
        if (isLoading) {
            binding.progressBar.visibility = View.VISIBLE
        } else {
            binding.progressBar.visibility = View.GONE
        }
    }

    override fun onResume() {
        super.onResume()
        if (::binding.isInitialized) {
            binding.previewView.implementationMode = COMPATIBLE
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        stopListening()
        cameraExecutor.shutdown()
        recognizer?.close()
        voskModel?.close()
    }

    companion object {
        private const val TAG = "MAIN"
    }
}