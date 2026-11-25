package httpapi_test

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"camo/server/internal/httpapi"
	"camo/server/internal/relay"

	"github.com/pion/webrtc/v4"
)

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
		for _, want := range []string{"audio-btn", "hasAudio", "setMuted", "call-btn", "canCallVideo", "call-pip"} {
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
