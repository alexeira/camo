package web

import _ "embed"

//go:embed view.html
var ViewHTML []byte

//go:embed camera.html
var CameraHTML []byte

//go:embed display.html
var DisplayHTML []byte
