package com.nejiwwkr.clarity.model

import com.google.gson.annotations.SerializedName


data class MessageContent(
    val type: String,
    val text: String? = null,
    @SerializedName("image_url") val imageUrl: Map<String, String>? = null
)

data class Message(
    val role: String,
    val content: List<MessageContent>
)

data class QwenRequest(
    val model: String = "qwen3-vl-plus",  // 使用通义千问视觉模型
    val messages: List<Message>
)

data class QwenChoice(
    val message: QwenMessage
)

data class QwenMessage(
    val role: String,
    val content: String
)

data class QwenResponse(
    val choices: List<QwenChoice>
)