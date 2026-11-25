package main

import (
	"log"
	"slices"

	"github.com/egoist/mygo"
)

func main() {
	mygo.Bind(NewSignal(nil))
	mygo.Bind(&PowerControl{})

	mygo.App.WhenReady(func() {
		mygo.SystemBars.SetStyle(mygo.BarStyleLight)
		win := mygo.NewWindow(mygo.WindowOptions{
			Title:           "Camo",
			Width:           420,
			Height:          780,
			BackgroundColor: "#000000",
			URL:             "/",
			Page: mygo.PageOptions{
				BackgroundThrottling: mygo.ThrottlingOff,
				Autoplay:             mygo.AutoplayAllow,
			},
		})
		win.Page().SetPermissionHandler(func(req mygo.PermissionRequest) bool {
			return len(req.Permissions) > 0 && !slices.ContainsFunc(req.Permissions, func(p mygo.Permission) bool {
				return p != mygo.PermissionCamera
			})
		})
	})

	if err := mygo.App.Run(); err != nil {
		log.Fatal(err)
	}
}
