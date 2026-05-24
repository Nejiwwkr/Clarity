package com.nejiwwkr.clarity

import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.vosk.Model
import org.vosk.Recognizer
import android.Manifest
import androidx.activity.enableEdgeToEdge
import okio.IOException

class RecognitionActivity : AppCompatActivity() {

    // UI组件
    private lateinit var tvResult: TextView
    private lateinit var btnStart: Button
    private lateinit var btnStop: Button

    // Vosk相关对象
    private var voskModel: Model? = null
    private var recognizer: Recognizer? = null
    private var recordingThread: Thread? = null
    private var isRecording = false

    // 音频录制相关参数 (必须与Vosk模型要求的采样率一致)
    private val SAMPLE_RATE = 16000 // 16kHz 采样率
    private val CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO
    private val AUDIO_FORMAT = AudioFormat.ENCODING_PCM_16BIT

    companion object {
        const val PERMISSION_REQUEST_RECORD_AUDIO = 1
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_recognition)

        // 初始化视图
        tvResult = findViewById(R.id.tv_result)
        btnStart = findViewById(R.id.btn_start)
        btnStop = findViewById(R.id.btn_stop)

        // 检查并请求录音权限
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this,
                arrayOf(Manifest.permission.RECORD_AUDIO),
                PERMISSION_REQUEST_RECORD_AUDIO)
        } else {
            // 权限已授予，初始化Vosk引擎
            initVosk()
        }

        // 设置按钮点击事件
        btnStart.setOnClickListener { startRecognition() }
        btnStop.setOnClickListener { stopRecognition() }
    }

    /**
     * 初始化Vosk模型和识别器
     */
    private fun initVosk() {
        // 在后台线程加载模型，避免阻塞UI
        Thread {
            try {
                // 从assets目录复制模型到应用的内部存储空间
                // 注意：这里的路径需要根据你的assets文件夹结构来设定
                val modelPath = copyModelFromAssets()
                if (modelPath != null) {
                    voskModel = Model(modelPath)
                    // 创建识别器，指定采样率
                    recognizer = Recognizer(voskModel, SAMPLE_RATE.toFloat())
                    runOnUiThread {
                        Toast.makeText(this, "模型加载成功，可以开始识别", Toast.LENGTH_SHORT).show()
                        btnStart.isEnabled = true
                    }
                } else {
                    runOnUiThread {
                        Toast.makeText(this, "模型加载失败，请检查assets目录", Toast.LENGTH_SHORT).show()
                    }
                }
            } catch (e: IOException) {
                e.printStackTrace()
                runOnUiThread {
                    Toast.makeText(this, "Vosk初始化失败: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }.start()
    }

    /**
     * 将模型从assets目录复制到应用私有目录，并返回模型路径
     */
    private fun copyModelFromAssets(): String? {
        // 目标路径: /data/data/your.package/files/vosk-model-small-cn-0.22
        val modelDir = getExternalFilesDir(null)?.let {
            java.io.File(it, "vosk-model-small-cn-0.22")
        } ?: java.io.File(filesDir, "vosk-model-small-cn-0.22")

        if (modelDir.exists()) {
            return modelDir.absolutePath // 如果已存在，直接返回
        }

        // 使用AssetManager复制文件
        return try {
            val assetManager = assets
            val modelAssetPath = "vosk-model-small-cn-0.22" // assets中的文件夹名
            modelDir.mkdirs()

            // 递归复制assets中的模型文件
            copyAssets(modelAssetPath, modelDir.absolutePath)
            modelDir.absolutePath
        } catch (e: IOException) {
            e.printStackTrace()
            null
        }
    }

    @Throws(IOException::class)
    private fun copyAssets(path: String, targetPath: String) {
        val assetManager = assets
        val files = assetManager.list(path) ?: return
        val targetDir = java.io.File(targetPath)
        if (!targetDir.exists() && !targetDir.mkdirs()) return

        for (fileName in files) {
            val assetFilePath = "$path/$fileName"
            val targetFile = java.io.File(targetPath, fileName)

            if (assetManager.list(assetFilePath)?.isNotEmpty() == true) {
                // 是子目录，递归调用
                copyAssets(assetFilePath, targetFile.absolutePath)
            } else {
                // 是文件，执行复制
                assetManager.open(assetFilePath).use { inputStream ->
                    java.io.FileOutputStream(targetFile).use { outputStream ->
                        inputStream.copyTo(outputStream)
                    }
                }
            }
        }
    }

    /**
     * 开始录音和识别
     */
    private fun startRecognition() {
        // 1. 首先检查权限
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED) {
            Toast.makeText(this, "缺少录音权限，无法开始识别", Toast.LENGTH_SHORT).show()
            // 可以选择重新请求权限
            ActivityCompat.requestPermissions(this,
                arrayOf(Manifest.permission.RECORD_AUDIO),
                PERMISSION_REQUEST_RECORD_AUDIO)
            return
        }

        if (recognizer == null) {
            Toast.makeText(this, "识别器未就绪", Toast.LENGTH_SHORT).show()
            return
        }

        // 重置识别器，清除之前的音频状态
        recognizer?.reset()
        isRecording = true

        // 更新UI状态
        btnStart.isEnabled = false
        btnStop.isEnabled = true
        tvResult.text = "正在聆听..."

        // 启动录音线程
        recordingThread = Thread {
            try {
                // 计算缓冲区大小
                val bufferSize = AudioRecord.getMinBufferSize(SAMPLE_RATE, CHANNEL_CONFIG, AUDIO_FORMAT)
                val audioBuffer = ByteArray(bufferSize)

                // 初始化AudioRecord - 在已经检查权限的代码块内调用
                val audioRecord = AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    SAMPLE_RATE,
                    CHANNEL_CONFIG,
                    AUDIO_FORMAT,
                    bufferSize
                )

                if (audioRecord.state != AudioRecord.STATE_INITIALIZED) {
                    runOnUiThread {
                        Toast.makeText(this, "麦克风初始化失败", Toast.LENGTH_SHORT).show()
                        stopRecognition()
                    }
                    return@Thread
                }

                audioRecord.startRecording()

                while (isRecording) {
                    val bytesRead = audioRecord.read(audioBuffer, 0, audioBuffer.size)
                    if (bytesRead > 0) {
                        // 将音频数据传给识别器
                        if (recognizer?.acceptWaveForm(audioBuffer, bytesRead) == true) {
                            // 当一句话结束时（通常是一段静音后），获取最终结果
                            val resultJson = recognizer?.result
                            // 解析JSON获取文本
                            val resultText = parseResultJson(resultJson)
                            runOnUiThread {
                                tvResult.text = resultText
                            }
                        } else {
                            // 获取部分结果（实时中间结果）
                            val partialJson = recognizer?.partialResult
                            val partialText = parsePartialJson(partialJson)
                            runOnUiThread {
                                tvResult.text = partialText
                            }
                        }
                    }
                }

                // 清理录音资源
                audioRecord.stop()
                audioRecord.release()
            } catch (e: SecurityException) {
                // 捕获可能的安全异常（虽然理论上不会发生，但为了安全起见）
                runOnUiThread {
                    Toast.makeText(this, "录音权限被拒绝: ${e.message}", Toast.LENGTH_SHORT).show()
                    stopRecognition()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "录音出错: ${e.message}", Toast.LENGTH_SHORT).show()
                    stopRecognition()
                }
            }
        }
        recordingThread?.start()
    }

    /**
     * 停止识别
     */
    private fun stopRecognition() {
        isRecording = false
        recordingThread?.join(1000) // 等待线程结束
        recordingThread = null

        // 获取最终结果
        val finalResultJson = recognizer?.finalResult
        val finalText = parseResultJson(finalResultJson)
        if (finalText.isNotEmpty()) {
            tvResult.text = finalText
        }

        // 更新UI
        runOnUiThread {
            btnStart.isEnabled = true
            btnStop.isEnabled = false
        }
    }

    /**
     * 解析Vosk的最终结果JSON
     * 格式: {"text": "你好世界", "result": [...]}
     */
    private fun parseResultJson(json: String?): String {
        if (json.isNullOrEmpty()) return ""
        return try {
            val obj = org.json.JSONObject(json)
            obj.getString("text")
        } catch (e: Exception) {
            ""
        }
    }

    /**
     * 解析Vosk的部分结果JSON
     * 格式: {"partial": "你好"}
     */
    private fun parsePartialJson(json: String?): String {
        if (json.isNullOrEmpty()) return ""
        return try {
            val obj = org.json.JSONObject(json)
            obj.getString("partial")
        } catch (e: Exception) {
            ""
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == PERMISSION_REQUEST_RECORD_AUDIO) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                initVosk()
            } else {
                Toast.makeText(this, "需要录音权限才能使用语音识别功能", Toast.LENGTH_LONG).show()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        // 释放资源
        isRecording = false
        recordingThread?.join(100)
        recognizer?.close()
        voskModel?.close()
    }
}