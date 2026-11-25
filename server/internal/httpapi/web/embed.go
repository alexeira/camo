package web

import _ "embed"

//go:embed view.html
var ViewHTML []byte

//go:embed camera.html
var CameraHTML []byte

//go:embed display.html
var DisplayHTML []byte

//go:embed assets/milo.png
var MiloPNG []byte

//go:embed assets/luna.png
var LunaPNG []byte
