package httpapi

import (
	"encoding/json"
	"errors"
	"net/http"
	"strings"

	"camo/server/internal/httpapi/web"
	"camo/server/internal/relay"
	"github.com/pion/webrtc/v4"
)

const maxSignalingBodyBytes = 1 << 20

func NewHandler(hub *relay.Hub) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/view", http.StatusFound)
	})

	mux.HandleFunc("GET /view", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write(web.ViewHTML)
	})

	mux.HandleFunc("GET /camera", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write(web.CameraHTML)
	})

	mux.HandleFunc("GET /display", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write(web.DisplayHTML)
	})

	mux.HandleFunc("GET /api/status", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, hub.Status())
	})

	mux.HandleFunc("POST /api/publish", func(w http.ResponseWriter, r *http.Request) {
		offer, err := decodeOffer(w, r)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		camID := r.URL.Query().Get("cam")
		answer, err := hub.HandlePublish(r.Context(), camID, offer)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, answer)
	})

	mux.HandleFunc("POST /api/view", func(w http.ResponseWriter, r *http.Request) {
		offer, err := decodeOffer(w, r)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		camID := r.URL.Query().Get("cam")
		answer, err := hub.HandleView(r.Context(), camID, offer)
		if err != nil {
			if errors.Is(err, relay.ErrOffline) {
				writeError(w, http.StatusServiceUnavailable, err.Error())
				return
			}
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, answer)
	})

	mux.HandleFunc("POST /api/call/publish", func(w http.ResponseWriter, r *http.Request) {
		offer, err := decodeOffer(w, r)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		answer, err := hub.HandleCallPublish(r.Context(), r.URL.Query().Get("target"), offer)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, answer)
	})

	mux.HandleFunc("POST /api/call/view", func(w http.ResponseWriter, r *http.Request) {
		offer, err := decodeOffer(w, r)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		answer, err := hub.HandleCallView(r.Context(), r.URL.Query().Get("target"), offer)
		if err != nil {
			if errors.Is(err, relay.ErrOffline) {
				writeError(w, http.StatusServiceUnavailable, err.Error())
				return
			}
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, answer)
	})

	mux.HandleFunc("POST /api/call/stop", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]bool{"stopped": hub.StopCall(r.URL.Query().Get("target"))})
	})

	mux.HandleFunc("GET /api/call/status", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, hub.CallStatuses())
	})

	return withCORS(mux)
}

func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			w.Header().Set("Access-Control-Allow-Origin", "*")
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
			if r.Method == http.MethodOptions {
				w.WriteHeader(http.StatusNoContent)
				return
			}
		}
		next.ServeHTTP(w, r)
	})
}

func decodeOffer(w http.ResponseWriter, r *http.Request) (webrtc.SessionDescription, error) {
	r.Body = http.MaxBytesReader(w, r.Body, maxSignalingBodyBytes)
	defer func() {
		_ = r.Body.Close()
	}()

	var offer webrtc.SessionDescription
	if err := json.NewDecoder(r.Body).Decode(&offer); err != nil {
		return webrtc.SessionDescription{}, errors.New("invalid JSON offer")
	}
	if offer.Type != webrtc.SDPTypeOffer || strings.TrimSpace(offer.SDP) == "" {
		return webrtc.SessionDescription{}, errors.New("offer must have type 'offer' and non-empty sdp")
	}
	return offer, nil
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
