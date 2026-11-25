package display_test

import (
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"camo/server/internal/display"
)

func TestBuildBrowserArgs(t *testing.T) {
	got := display.BuildBrowserArgs("http://127.0.0.1:8080/display?target=pieza", "/tmp/profile")
	for _, want := range []string{
		"--app=http://127.0.0.1:8080/display?target=pieza",
		"--kiosk",
		"--start-fullscreen",
		"--ozone-platform=wayland",
		"--autoplay-policy=no-user-gesture-required",
		"--user-data-dir=/tmp/profile",
		"--no-first-run",
		"--no-default-browser-check",
		"--disable-session-crashed-bubble",
		"--disable-infobars",
		"--disable-features=TranslateUI",
		"--class=camo-call",
	} {
		if !slices.Contains(got, want) {
			t.Fatalf("args missing %q: %v", want, got)
		}
	}
}

func touch(t *testing.T, path string) {
	t.Helper()
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatalf("create %s: %v", path, err)
	}
}

func TestDiscoverWaylandEnv(t *testing.T) {
	dir := t.TempDir()
	touch(t, filepath.Join(dir, "wayland-0.lock"))
	touch(t, filepath.Join(dir, "wayland-1"))
	touch(t, filepath.Join(dir, "wayland-1.lock"))
	touch(t, filepath.Join(dir, "niri.wayland-1.123.sock"))

	wayland, niri := display.DiscoverWaylandEnv(dir, "", "")
	if wayland != "wayland-1" || niri != filepath.Join(dir, "niri.wayland-1.123.sock") {
		t.Fatalf("discovered wayland=%q niri=%q", wayland, niri)
	}

	wayland, niri = display.DiscoverWaylandEnv(dir, "wayland-9", "/custom/niri.sock")
	if wayland != "wayland-9" || niri != "/custom/niri.sock" {
		t.Fatalf("configured values overridden: wayland=%q niri=%q", wayland, niri)
	}

	wayland, niri = display.DiscoverWaylandEnv(t.TempDir(), "", "")
	if wayland != "" || niri != "" {
		t.Fatalf("empty dir should discover nothing, got wayland=%q niri=%q", wayland, niri)
	}
}

func TestResolveRuntimeDir(t *testing.T) {
	t.Setenv("XDG_RUNTIME_DIR", "/run/user/4242")
	if got := display.ResolveRuntimeDir(""); got != "/run/user/4242" {
		t.Fatalf("env fallback = %q", got)
	}
	if got := display.ResolveRuntimeDir("/explicit"); got != "/explicit" {
		t.Fatalf("explicit = %q", got)
	}
	t.Setenv("XDG_RUNTIME_DIR", "")
	if got := display.ResolveRuntimeDir(""); got != "/run/user/"+strconv.Itoa(os.Getuid()) {
		t.Fatalf("uid fallback = %q", got)
	}
}

func writeScript(t *testing.T, path, body string) {
	t.Helper()
	if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body), 0o700); err != nil {
		t.Fatalf("write script: %v", err)
	}
}

func waitFor(t *testing.T, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", desc)
}

func readFile(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return string(data)
}

func TestManagerLifecycle(t *testing.T) {
	work := t.TempDir()
	runtimeDir := t.TempDir()
	touch(t, filepath.Join(runtimeDir, "wayland-3"))
	touch(t, filepath.Join(runtimeDir, "niri.wayland-3.9.sock"))

	starts := filepath.Join(work, "starts")
	pidFile := filepath.Join(work, "pid")
	argsFile := filepath.Join(work, "args")
	envFile := filepath.Join(work, "env")
	niriFile := filepath.Join(work, "niri")

	browser := filepath.Join(work, "browser.sh")
	writeScript(t, browser, `echo started >> "`+starts+`"
echo $$ > "`+pidFile+`"
echo "$@" > "`+argsFile+`"
echo "$WAYLAND_DISPLAY|$NIRI_SOCKET|$PULSE_SERVER|$XDG_RUNTIME_DIR" > "`+envFile+`"
trap 'exit 0' TERM
while :; do sleep 0.05; done
`)
	niri := filepath.Join(work, "niri.sh")
	writeScript(t, niri, `echo "$@" > "`+niriFile+`"
`)

	mgr := display.NewManager(display.Config{
		Target:     "Pieza",
		DisplayURL: "http://127.0.0.1:8080/display?target=pieza",
		BrowserBin: browser,
		NiriBin:    niri,
		RuntimeDir: runtimeDir,
	})
	t.Cleanup(mgr.Close)

	mgr.OnCallChange("comedor", true, false, true)
	time.Sleep(150 * time.Millisecond)
	if readFile(starts) != "" {
		t.Fatal("browser started for a different target")
	}

	mgr.OnCallChange("pieza", true, true, true)
	waitFor(t, "browser start", func() bool { return strings.TrimSpace(readFile(argsFile)) != "" })
	mgr.OnCallChange("pieza", true, true, true)
	time.Sleep(150 * time.Millisecond)
	if n := strings.Count(readFile(starts), "started"); n != 1 {
		t.Fatalf("expected idempotent start, browser launched %d times", n)
	}

	wantEnv := "wayland-3|" + filepath.Join(runtimeDir, "niri.wayland-3.9.sock") + "|unix:" + filepath.Join(runtimeDir, "pulse", "native") + "|" + runtimeDir
	waitFor(t, "env file", func() bool { return strings.TrimSpace(readFile(envFile)) != "" })
	if got := strings.TrimSpace(readFile(envFile)); got != wantEnv {
		t.Fatalf("browser env = %q, want %q", got, wantEnv)
	}
	if got := strings.TrimSpace(readFile(niriFile)); got != "msg action power-on-monitors" {
		t.Fatalf("niri args = %q", got)
	}

	args := strings.TrimSpace(readFile(argsFile))
	var profileDir string
	for _, a := range strings.Fields(args) {
		if v, ok := strings.CutPrefix(a, "--user-data-dir="); ok {
			profileDir = v
		}
	}
	if profileDir == "" {
		t.Fatalf("no --user-data-dir in %q", args)
	}
	if _, err := os.Stat(profileDir); err != nil {
		t.Fatalf("profile dir should exist while running: %v", err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(readFile(pidFile)))
	if err != nil {
		t.Fatalf("pid file: %v", err)
	}

	mgr.OnCallChange("pieza", false, false, false)
	if _, err := os.Stat(profileDir); !os.IsNotExist(err) {
		t.Fatalf("profile dir should be removed after stop, stat err=%v", err)
	}
	if err := syscall.Kill(pid, 0); err == nil {
		t.Fatalf("browser process %d still alive after stop", pid)
	}

	mgr.OnCallChange("pieza", false, false, false)
}

func TestManagerCleansUpWhenBrowserExitsEarlyAndRestarts(t *testing.T) {
	work := t.TempDir()
	starts := filepath.Join(work, "starts")
	browser := filepath.Join(work, "browser.sh")
	writeScript(t, browser, `echo started >> "`+starts+`"
exit 0
`)
	mgr := display.NewManager(display.Config{Target: "pieza", DisplayURL: "http://x/display", BrowserBin: browser, RuntimeDir: t.TempDir()})
	t.Cleanup(mgr.Close)

	mgr.OnCallChange("pieza", true, true, true)
	waitFor(t, "first start", func() bool { return strings.Count(readFile(starts), "started") == 1 })
	var restarted bool
	for range 100 {
		mgr.OnCallChange("pieza", true, true, true)
		if strings.Count(readFile(starts), "started") >= 2 {
			restarted = true
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !restarted {
		t.Fatal("manager did not relaunch after the browser exited on its own")
	}
}

func TestManagerMissingBrowserDoesNotPanic(t *testing.T) {
	mgr := display.NewManager(display.Config{Target: "pieza", BrowserBin: filepath.Join(t.TempDir(), "nope"), RuntimeDir: t.TempDir()})
	mgr.OnCallChange("pieza", true, true, true)
	mgr.OnCallChange("pieza", false, false, false)
}
