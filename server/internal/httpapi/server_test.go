package httpapi_test

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"camo/server/internal/httpapi"
	"camo/server/internal/relay"
	"camo/server/internal/vision"

	"github.com/pion/webrtc/v4"
)

type stubSnapshots map[string]vision.Snapshot

func (s stubSnapshots) Latest(cameraID string) (vision.Snapshot, bool) {
	snap, ok := s[cameraID]
	return snap, ok
}

func TestHTTPHandlers(t *testing.T) {
	hub, err := relay.NewHub(relay.Config{})
	if err != nil {
		t.Fatalf("NewHub: %v", err)
	}
	defer func() {
		_ = hub.Close()
	}()

	h := httpapi.NewHandler(hub)

	t.Run("GET root redirects to /view", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusFound || rec.Header().Get("Location") != "/view" {
			t.Fatalf("expected 302 to /view, got %d (%q)", rec.Code, rec.Header().Get("Location"))
		}
	})

	t.Run("GET /view serves viewer grid page", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/view", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "CameraTile") {
			t.Fatalf("unexpected /view response: %d", rec.Code)
		}
		for _, want := range []string{"audio-btn", "hasAudio", "setMuted", "call-btn", "canCallVideo", "call-pip", "det-overlay", "ia-btn", "camo.showDetections", "/api/detections", "activity-panel", "/api/events", "/api/zones", "zone-overlay", "ac-avatar", "/api/cats"} {
			if !strings.Contains(rec.Body.String(), want) {
				t.Fatalf("/view missing %q", want)
			}
		}
	})

	t.Run("GET /camera serves notebook camera page", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/camera", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "<video") {
			t.Fatalf("unexpected /camera response: %d", rec.Code)
		}
	})

	t.Run("GET /api/status returns offline JSON with empty cameras list", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/api/status", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		body := rec.Body.String()
		if rec.Code != http.StatusOK || !strings.Contains(body, `"online":false`) || !strings.Contains(body, `"cameras":[]`) {
			t.Fatalf("unexpected /api/status response: %d %s", rec.Code, body)
		}
	})

	t.Run("GET /api/status reports audio for a source with audio", func(t *testing.T) {
		src, err := hub.OpenLocalSourceWithAudio(
			"audio-cam",
			webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeVP8},
			webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeOpus, ClockRate: 48000, Channels: 2},
		)
		if err != nil {
			t.Fatalf("OpenLocalSourceWithAudio: %v", err)
		}
		defer func() { _ = src.Close() }()

		req := httptest.NewRequest(http.MethodGet, "/api/status", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		body := rec.Body.String()
		if !strings.Contains(body, `"hasAudio":true`) || !strings.Contains(body, `"audioCodec":"audio/opus"`) {
			t.Fatalf("unexpected /api/status response: %s", body)
		}
	})

	t.Run("POST /api/view returns 503 when camera is offline", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodPost, "/api/view?cam=pieza", strings.NewReader(`{"type":"offer","sdp":"v=0\r\n"}`))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("expected 503, got %d: %s", rec.Code, rec.Body.String())
		}
	})

	t.Run("POST /api/publish rejects invalid JSON and empty SDP", func(t *testing.T) {
		for _, body := range []string{`{invalid`, `{"type":"offer","sdp":""}`, `{"type":"answer","sdp":"v=0"}`} {
			req := httptest.NewRequest(http.MethodPost, "/api/publish?cam=living", strings.NewReader(body))
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("expected 400 for %s, got %d", body, rec.Code)
			}
		}
	})

	t.Run("GET /display serves the call display page", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/display?target=pieza", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		body := rec.Body.String()
		if rec.Code != http.StatusOK || !strings.Contains(body, "/api/call/view") || !strings.Contains(body, "Llamada finalizada") {
			t.Fatalf("unexpected /display response: %d", rec.Code)
		}
		if rec.Header().Get("Cache-Control") != "no-store" {
			t.Fatalf("/display must be no-store, got %q", rec.Header().Get("Cache-Control"))
		}
	})

	t.Run("GET /api/call/status returns an empty list when idle", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/api/call/status", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK || strings.TrimSpace(rec.Body.String()) != "[]" {
			t.Fatalf("unexpected /api/call/status response: %d %s", rec.Code, rec.Body.String())
		}
	})

	t.Run("POST /api/call/view returns 503 when no call is active", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodPost, "/api/call/view?target=pieza", strings.NewReader(`{"type":"offer","sdp":"v=0\r\n"}`))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("expected 503, got %d: %s", rec.Code, rec.Body.String())
		}
	})

	t.Run("POST /api/call/publish rejects invalid JSON, empty SDP and offers without media", func(t *testing.T) {
		for _, body := range []string{`{invalid`, `{"type":"offer","sdp":""}`, `{"type":"answer","sdp":"v=0"}`, `{"type":"offer","sdp":"v=0\r\n"}`} {
			req := httptest.NewRequest(http.MethodPost, "/api/call/publish?target=comedor", strings.NewReader(body))
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("expected 400 for %s, got %d", body, rec.Code)
			}
		}
	})

	t.Run("POST /api/call/stop accepts an empty body", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodPost, "/api/call/stop?target=pieza", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"stopped":false`) {
			t.Fatalf("unexpected /api/call/stop response: %d %s", rec.Code, rec.Body.String())
		}
	})

	t.Run("OPTIONS /api/publish returns CORS 204", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodOptions, "/api/publish", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusNoContent || rec.Header().Get("Access-Control-Allow-Origin") != "*" {
			t.Fatalf("unexpected OPTIONS response: %d headers=%v", rec.Code, rec.Header())
		}
	})
}

func TestVisionHandlers(t *testing.T) {
	hub, err := relay.NewHub(relay.Config{})
	if err != nil {
		t.Fatalf("NewHub: %v", err)
	}
	defer func() { _ = hub.Close() }()

	do := func(h http.Handler, method, target, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, target, strings.NewReader(body))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}

	t.Run("disabled vision", func(t *testing.T) {
		h := httpapi.NewHandler(hub)
		if rec := do(h, http.MethodGet, "/api/snapshot?cam=pieza", ""); rec.Code != http.StatusNotFound {
			t.Fatalf("snapshot: expected 404, got %d", rec.Code)
		}
		if rec := do(h, http.MethodPost, "/api/detections?cam=pieza", `{"boxes":[]}`); rec.Code != http.StatusNotFound {
			t.Fatalf("POST detections: expected 404, got %d", rec.Code)
		}
		rec := do(h, http.MethodGet, "/api/detections", "")
		if rec.Code != http.StatusOK || strings.TrimSpace(rec.Body.String()) != `{"cameras":{}}` {
			t.Fatalf("GET detections: %d %s", rec.Code, rec.Body.String())
		}
	})

	stamp := time.Date(2026, 11, 25, 12, 0, 0, 123456789, time.UTC)
	jpegBytes := []byte{0xFF, 0xD8, 0xFF, 0xD9}
	store := vision.NewDetectionStore(time.Minute)
	h := httpapi.NewHandlerWithVision(hub, stubSnapshots{"pieza": {JPEG: jpegBytes, UpdatedAt: stamp}}, store)

	t.Run("snapshot", func(t *testing.T) {
		rec := do(h, http.MethodGet, "/api/snapshot?cam=Pieza", "")
		if rec.Code != http.StatusOK || !bytes.Equal(rec.Body.Bytes(), jpegBytes) {
			t.Fatalf("expected 200 with the JPEG, got %d %q", rec.Code, rec.Body.String())
		}
		for header, want := range map[string]string{
			"Content-Type":     "image/jpeg",
			"Cache-Control":    "no-store",
			"X-Camo-Timestamp": stamp.Format(time.RFC3339Nano),
		} {
			if got := rec.Header().Get(header); got != want {
				t.Fatalf("%s = %q, want %q", header, got, want)
			}
		}
		if rec := do(h, http.MethodGet, "/api/snapshot?cam=living", ""); rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("expected 503 without a snapshot, got %d", rec.Code)
		}
	})

	t.Run("POST detections stores sanitized boxes", func(t *testing.T) {
		body := `{"boxes":[{"label":"Gato","confidence":0.8,"x1":0.1,"y1":0.2,"x2":0.5,"y2":0.9},{"x1":0.5,"y1":0.5,"x2":0.4,"y2":0.6}]}`
		rec := do(h, http.MethodPost, "/api/detections?cam=pieza", body)
		if rec.Code != http.StatusOK || strings.TrimSpace(rec.Body.String()) != `{"count":1,"ok":true}` {
			t.Fatalf("unexpected response: %d %s", rec.Code, rec.Body.String())
		}
	})

	t.Run("POST detections rejects bad and oversized bodies", func(t *testing.T) {
		huge := `{"boxes":[],"pad":"` + strings.Repeat("x", 70<<10) + `"}`
		for _, body := range []string{`{invalid`, ``, huge} {
			if rec := do(h, http.MethodPost, "/api/detections?cam=pieza", body); rec.Code != http.StatusBadRequest {
				t.Fatalf("expected 400 for %.20q, got %d", body, rec.Code)
			}
		}
	})

	t.Run("GET detections", func(t *testing.T) {
		do(h, http.MethodPost, "/api/detections?cam=living", `{"boxes":[{"x1":0,"y1":0,"x2":1,"y2":1}]}`)

		type response struct {
			Cameras map[string]vision.CameraDetections `json:"cameras"`
		}
		decode := func(target string) response {
			rec := do(h, http.MethodGet, target, "")
			var out response
			if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &out) != nil {
				t.Fatalf("%s: %d %s", target, rec.Code, rec.Body.String())
			}
			return out
		}

		if all := decode("/api/detections"); len(all.Cameras) != 2 || all.Cameras["pieza"].Boxes[0].Label != "Gato" || all.Cameras["living"].Boxes[0].Label != "gato" {
			t.Fatalf("unexpected cameras: %+v", all.Cameras)
		}
		if one := decode("/api/detections?cam=PIEZA"); len(one.Cameras) != 1 || one.Cameras["pieza"].CameraID != "pieza" {
			t.Fatalf("unexpected single camera: %+v", one.Cameras)
		}
		if none := decode("/api/detections?cam=comedor"); len(none.Cameras) != 0 {
			t.Fatalf("expected empty map, got %+v", none.Cameras)
		}
	})
}

func TestActivityEndpoints(t *testing.T) {
	hub, err := relay.NewHub(relay.Config{})
	if err != nil {
		t.Fatalf("NewHub: %v", err)
	}
	defer func() {
		_ = hub.Close()
	}()

	do := func(h http.Handler, method, target, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, target, strings.NewReader(body))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}

	t.Run("disabled", func(t *testing.T) {
		h := httpapi.NewHandler(hub)
		for _, c := range []struct{ method, target, body string }{
			{http.MethodGet, "/api/zones", ""},
			{http.MethodPut, "/api/zones?cam=pieza", `{"zones":[]}`},
			{http.MethodGet, "/api/events", ""},
			{http.MethodPost, "/api/events", `{"text":"hola"}`},
			{http.MethodPost, "/api/media", "RIFF"},
			{http.MethodGet, "/api/media/a.webp", ""},
		} {
			if rec := do(h, c.method, c.target, c.body); rec.Code != http.StatusNotFound {
				t.Fatalf("%s %s: expected 404, got %d", c.method, c.target, rec.Code)
			}
		}
	})

	zones, err := vision.NewZoneStore("")
	if err != nil {
		t.Fatal(err)
	}
	events, err := vision.NewEventStore("", 0)
	if err != nil {
		t.Fatal(err)
	}
	photo := filepath.Join(t.TempDir(), "luna.png")
	if err := os.WriteFile(photo, []byte("\x89PNG\r\n\x1a\nfake"), 0o600); err != nil {
		t.Fatal(err)
	}
	cats, err := vision.NewCatRegistry([]vision.Cat{
		{ID: "luna", Name: "Luna", Profile: vision.ProfileOrange, Color: "#f97316", Photo: photo},
		{ID: "milo", Name: "Milo", Profile: vision.ProfileGrey},
	})
	if err != nil {
		t.Fatal(err)
	}
	events.SetCats(cats)
	h := httpapi.NewHandlerWithCats(hub, nil, nil, zones, events, nil, cats)

	t.Run("cats", func(t *testing.T) {
		rec := do(h, http.MethodGet, "/api/cats", "")
		var out struct {
			Cats []map[string]string `json:"cats"`
		}
		if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &out) != nil || len(out.Cats) != 2 {
			t.Fatalf("list: %d %s", rec.Code, rec.Body)
		}
		if out.Cats[0]["avatar"] != "/api/cats/luna/photo" || out.Cats[0]["name"] != "Luna" || out.Cats[1]["avatar"] != "" {
			t.Fatalf("views: %+v", out.Cats)
		}
		if strings.Contains(rec.Body.String(), photo) {
			t.Fatal("photo path leaked in /api/cats")
		}
		rec = do(h, http.MethodGet, "/api/cats/luna/photo", "")
		if rec.Code != http.StatusOK || rec.Header().Get("Content-Type") != "image/png" ||
			!bytes.HasPrefix(rec.Body.Bytes(), []byte("\x89PNG")) {
			t.Fatalf("photo: %d %v", rec.Code, rec.Header())
		}
		for _, target := range []string{"/api/cats/milo/photo", "/api/cats/nadie/photo"} {
			if rec := do(h, http.MethodGet, target, ""); rec.Code != http.StatusNotFound {
				t.Fatalf("%s: expected 404, got %d", target, rec.Code)
			}
		}
	})

	t.Run("cats empty without config", func(t *testing.T) {
		rec := do(httpapi.NewHandler(hub), http.MethodGet, "/api/cats", "")
		if rec.Code != http.StatusOK || strings.TrimSpace(rec.Body.String()) != `{"cats":[]}` {
			t.Fatalf("%d %s", rec.Code, rec.Body)
		}
	})

	t.Run("zones never null", func(t *testing.T) {
		rec := do(h, http.MethodGet, "/api/zones", "")
		if rec.Code != http.StatusOK || strings.TrimSpace(rec.Body.String()) != `{"zones":[]}` {
			t.Fatalf("unexpected: %d %s", rec.Code, rec.Body.String())
		}
	})

	t.Run("PUT zones validates and stores", func(t *testing.T) {
		if rec := do(h, http.MethodPut, "/api/zones", `{"zones":[]}`); rec.Code != http.StatusBadRequest {
			t.Fatalf("missing cam: expected 400, got %d", rec.Code)
		}
		if rec := do(h, http.MethodPut, "/api/zones?cam=pieza", `{nope`); rec.Code != http.StatusBadRequest {
			t.Fatalf("bad JSON: expected 400, got %d", rec.Code)
		}
		huge := `{"zones":[],"pad":"` + strings.Repeat("x", 70<<10) + `"}`
		if rec := do(h, http.MethodPut, "/api/zones?cam=pieza", huge); rec.Code != http.StatusBadRequest {
			t.Fatalf("oversized: expected 400, got %d", rec.Code)
		}

		body := `{"zones":[{"name":"Comida","action":"Fue a comer.","x1":0.1,"y1":0.1,"x2":0.4,"y2":0.5},{"name":"mala","x1":0.5,"y1":0.5,"x2":0.5,"y2":0.9}]}`
		rec := do(h, http.MethodPut, "/api/zones?cam=Pieza", body)
		var out struct {
			Zones []vision.Zone `json:"zones"`
		}
		if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &out) != nil || len(out.Zones) != 1 || out.Zones[0].CameraID != "pieza" || out.Zones[0].ID == "" {
			t.Fatalf("PUT: %d %s", rec.Code, rec.Body.String())
		}

		rec = do(h, http.MethodGet, "/api/zones?cam=pieza", "")
		if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"name":"Comida"`) {
			t.Fatalf("GET: %d %s", rec.Code, rec.Body.String())
		}
		rec = do(h, http.MethodGet, "/api/zones?cam=comedor", "")
		if strings.TrimSpace(rec.Body.String()) != `{"zones":[]}` {
			t.Fatalf("other camera: %s", rec.Body.String())
		}
	})

	t.Run("events never null", func(t *testing.T) {
		rec := do(h, http.MethodGet, "/api/events", "")
		if rec.Code != http.StatusOK || strings.TrimSpace(rec.Body.String()) != `{"events":[],"lastSeen":{}}` {
			t.Fatalf("unexpected: %d %s", rec.Code, rec.Body.String())
		}
	})

	t.Run("POST and GET events", func(t *testing.T) {
		for _, body := range []string{`{nope`, `{"cat":"luna","text":"  "}`, `{"text":"` + strings.Repeat("x", 17<<10) + `"}`} {
			if rec := do(h, http.MethodPost, "/api/events", body); rec.Code != http.StatusBadRequest {
				t.Fatalf("expected 400 for %.30q, got %d", body, rec.Code)
			}
		}
		rec := do(h, http.MethodPost, "/api/events", `{"cat":"Luna","cameraId":"Pieza","zone":"Comida","kind":"zone","text":"Fue a comer."}`)
		var created vision.Event
		if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &created) != nil || created.ID == "" || created.Cat != "luna" || created.CameraID != "pieza" || created.CreatedAt.IsZero() {
			t.Fatalf("POST: %d %s", rec.Code, rec.Body.String())
		}
		do(h, http.MethodPost, "/api/events", `{"cat":"milo","cameraId":"pieza","text":"Descansando en pieza."}`)

		var out struct {
			Events   []vision.Event             `json:"events"`
			LastSeen map[string]vision.LastSeen `json:"lastSeen"`
		}
		rec = do(h, http.MethodGet, "/api/events?limit=10", "")
		if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &out) != nil || len(out.Events) != 2 || out.Events[0].Cat != "milo" {
			t.Fatalf("GET: %d %s", rec.Code, rec.Body.String())
		}
		if out.LastSeen["luna"].Zone != "Comida" || out.LastSeen["milo"].CameraID != "pieza" {
			t.Fatalf("lastSeen: %+v", out.LastSeen)
		}
		rec = do(h, http.MethodGet, "/api/events?cat=luna", "")
		out.Events = nil
		if json.Unmarshal(rec.Body.Bytes(), &out) != nil || len(out.Events) != 1 || out.Events[0].Cat != "luna" {
			t.Fatalf("filtered: %s", rec.Body.String())
		}
	})

	t.Run("CORS allows PUT", func(t *testing.T) {
		rec := do(h, http.MethodOptions, "/api/zones?cam=pieza", "")
		if rec.Code != http.StatusNoContent || !strings.Contains(rec.Header().Get("Access-Control-Allow-Methods"), "PUT") {
			t.Fatalf("OPTIONS: %d %v", rec.Code, rec.Header())
		}
	})
}

func TestMediaEndpoints(t *testing.T) {
	hub, err := relay.NewHub(relay.Config{})
	if err != nil {
		t.Fatalf("NewHub: %v", err)
	}
	defer func() {
		_ = hub.Close()
	}()
	events, err := vision.NewEventStore("", 0)
	if err != nil {
		t.Fatal(err)
	}
	media := vision.NewMediaStore(t.TempDir(), 0, 0)
	h := httpapi.NewHandlerWithMedia(hub, nil, nil, nil, events, media)

	do := func(method, target string, body []byte) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, target, bytes.NewReader(body))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}
	webp := append([]byte("RIFF\x10\x00\x00\x00WEBPVP8 "), bytes.Repeat([]byte{7}, 32)...)

	var uploaded struct {
		Name  string `json:"name"`
		URL   string `json:"url"`
		Bytes int    `json:"bytes"`
	}
	t.Run("upload", func(t *testing.T) {
		rec := do(http.MethodPost, "/api/media?prefix=comedor_silla", webp)
		if rec.Code != http.StatusCreated || json.Unmarshal(rec.Body.Bytes(), &uploaded) != nil ||
			uploaded.URL != "/api/media/"+uploaded.Name || uploaded.Bytes != len(webp) ||
			!strings.Contains(uploaded.Name, "_comedor_silla_") {
			t.Fatalf("upload: %d %s", rec.Code, rec.Body.String())
		}
	})

	t.Run("download", func(t *testing.T) {
		rec := do(http.MethodGet, uploaded.URL, nil)
		if rec.Code != http.StatusOK || rec.Header().Get("Content-Type") != "image/webp" ||
			rec.Header().Get("X-Content-Type-Options") != "nosniff" ||
			rec.Header().Get("Cache-Control") != "public, max-age=86400, immutable" ||
			!bytes.Equal(rec.Body.Bytes(), webp) {
			t.Fatalf("download: %d %v", rec.Code, rec.Header())
		}
	})

	t.Run("rejects non webp and empty", func(t *testing.T) {
		for _, body := range [][]byte{[]byte("\x89PNG\r\n\x1a\n....................."), nil} {
			if rec := do(http.MethodPost, "/api/media", body); rec.Code != http.StatusBadRequest {
				t.Fatalf("expected 400, got %d", rec.Code)
			}
		}
		huge := append([]byte("RIFF\x00\x00\x00\x00WEBP"), bytes.Repeat([]byte{1}, 5<<20)...)
		if rec := do(http.MethodPost, "/api/media", huge); rec.Code != http.StatusBadRequest {
			t.Fatalf("oversized: expected 400, got %d", rec.Code)
		}
	})

	t.Run("traversal and missing", func(t *testing.T) {
		for _, target := range []string{"/api/media/..%2fsecret.webp", "/api/media/a.png", "/api/media/x..y.webp"} {
			if rec := do(http.MethodGet, target, nil); rec.Code != http.StatusBadRequest && rec.Code != http.StatusNotFound {
				t.Fatalf("%s: expected 400/404, got %d", target, rec.Code)
			}
		}
		if rec := do(http.MethodGet, "/api/media/missing.webp", nil); rec.Code != http.StatusNotFound {
			t.Fatalf("missing: expected 404, got %d", rec.Code)
		}
	})

	t.Run("events carry media urls", func(t *testing.T) {
		body := `{"text":"Luna en la silla","imageUrl":"` + uploaded.URL + `","compareUrl":"https://evil.example/x.webp"}`
		rec := do(http.MethodPost, "/api/events", []byte(body))
		var created vision.Event
		if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &created) != nil ||
			created.ImageURL != uploaded.URL || created.CompareURL != "" {
			t.Fatalf("POST: %d %s", rec.Code, rec.Body.String())
		}
		rec = do(http.MethodGet, "/api/events", nil)
		if !strings.Contains(rec.Body.String(), `"imageUrl":"`+uploaded.URL+`"`) || strings.Contains(rec.Body.String(), "compareUrl") {
			t.Fatalf("GET: %s", rec.Body.String())
		}
	})
}
