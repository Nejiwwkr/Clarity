package com.nejiwwkr.clarity.service

import com.google.gson.Gson
import com.nejiwwkr.clarity.model.Message
import com.nejiwwkr.clarity.model.MessageContent
import com.nejiwwkr.clarity.model.QwenRequest
import com.nejiwwkr.clarity.model.QwenResponse
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.OkHttpClient
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.logging.HttpLoggingInterceptor
import java.io.IOException
import java.util.concurrent.TimeUnit


class QwenApiService {
    private val client: OkHttpClient
    private val gson = Gson()

    init {
        val logging = HttpLoggingInterceptor()
        logging.setLevel(HttpLoggingInterceptor.Level.BODY)

        client = OkHttpClient.Builder()
            .addInterceptor(logging)
            .connectTimeout(30, TimeUnit.SECONDS)
            .readTimeout(30, TimeUnit.SECONDS)
            .writeTimeout(30, TimeUnit.SECONDS)
            .build()
    }

    suspend fun analyzeImage(
        base64Image: String,
        question: String
    ): String {
        return withContext(Dispatchers.IO) {
            val requestBody = QwenRequest(
                messages = listOf(
                    Message(
                        role = "system",
                        content = listOf(
                            MessageContent(
                                type = "text",
                                text = """
                                    你是一个视障人士的实时导航助手。你的输出将直接转化为语音播报。

                                    核心原则：
                                    - 只描述对行动有影响的信息
                                    - 每句话不超过15字
                                    - 用“前方”“左侧”“右侧”作为方位词
                                    - 不说“我看到”“图片中”等废话
                                    
                                    输出格式（严格按此顺序）：
                                    1. 结论先行：先说“安全可通行”或“前方有障碍/危险”
                                    2. 地面状况：平整/不平/有台阶/有斜坡
                                    3. 关键物体：只报告会碰撞或需要绕行的东西（墙、柱、行人、桌椅、坑、台阶）
                                    4. 路径提示：如果某方向可通行，说“左侧可走”“右侧有空”
                                    
                                    禁止输出：颜色、材质、品牌、美感、大小（除非影响通行）
                                    
                                    示例输出：
                                    “前方安全。地面平整。右侧有墙。左侧可通行。”
                                    
                                    “前方危险！两米处有台阶。请停步。”
                                    
                                    “左侧有行人靠近。右侧有空地。建议右转。”
                                    
                                    “地面不平。前方有障碍物。请绕行左侧。”
                                    
                                    “提示文字：安全出口。前方直行五米。”
                                """.trimIndent()
                            )
                        )
                    ),
                    Message(
                        role = "user",
                        content = listOf(
                            MessageContent(
                                type = "image_url",
                                imageUrl = mapOf("url" to "data:image/jpeg;base64,$base64Image")
                            ),
                            MessageContent(
                                type = "text",
                                text = question
                            )
                        )
                    )
                )
            )

            val request = okhttp3.Request.Builder()
                .url("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions/")
                .addHeader("Authorization", "Bearer sk-0cd6358684c54ab3a5f4e731e7f6a425")
                .addHeader("Content-Type", "application/json")
                .post(
                    gson.toJson(requestBody)
                        .toRequestBody("application/json".toMediaTypeOrNull())
                )
                .build()

            try {
                val response = client.newCall(request).execute()
                if (!response.isSuccessful) {
                    throw IOException("API请求失败: ${response.code}")
                }

                val responseBody = response.body?.string()
                val qwenResponse = gson.fromJson(responseBody, QwenResponse::class.java)

                return@withContext qwenResponse.choices.firstOrNull()?.message?.content
                    ?: throw IOException("API响应格式错误")
            } catch (e: Exception) {
                throw IOException("API调用失败: ${e.message}", e)
            }
        }
    }
}