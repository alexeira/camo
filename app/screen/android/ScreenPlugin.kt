package dev.mygo

import android.view.WindowManager
import org.json.JSONObject

class ScreenPlugin : MyGoPlugin {
    override fun call(method: String, args: JSONObject, reply: PluginReply) {
        val activity = PluginHost.activity
        when (method) {
            "setBrightness" -> {
                if (activity == null) {
                    reply.success(null)
                    return
                }
                val level = args.optDouble("level", -1.0).toFloat()
                val lp = activity.window.attributes
                lp.screenBrightness = if (level < 0f) {
                    WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
                } else {
                    level.coerceIn(0.01f, 1.0f)
                }
                activity.window.attributes = lp
                reply.success(null)
            }
            "setKeepScreenOn" -> {
                if (activity == null) {
                    reply.success(null)
                    return
                }
                if (args.optBoolean("on", false)) {
                    activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                } else {
                    activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                }
                reply.success(null)
            }
            else -> reply.failure(PluginFailure("NoMethod", method))
        }
    }
}
