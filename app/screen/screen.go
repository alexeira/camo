package screen

import (
	"context"

	"github.com/egoist/mygo"
)

// SetBrightness adjusts the Android window screen brightness (0.01..1.0),
// or restores system control when level < 0.
func SetBrightness(ctx context.Context, level float64) error {
	p := mygo.Native("screen")
	if !p.Available() {
		return nil
	}
	return p.Call(ctx, "setBrightness", map[string]float64{"level": level}, nil)
}

// SetKeepScreenOn explicitly reinforces FLAG_KEEP_SCREEN_ON on Android's active Window.
func SetKeepScreenOn(ctx context.Context, on bool) error {
	p := mygo.Native("screen")
	if !p.Available() {
		return nil
	}
	return p.Call(ctx, "setKeepScreenOn", map[string]bool{"on": on}, nil)
}
