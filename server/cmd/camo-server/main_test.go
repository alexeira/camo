package main

import "testing"

func TestCallDisplayPageURL(t *testing.T) {
	cases := []struct{ configured, addr, target, want string }{
		{"", ":8080", "pieza", "http://127.0.0.1:8080/display?target=pieza"},
		{"", "0.0.0.0:9000", "Pieza Grande", "http://127.0.0.1:9000/display?target=pieza-grande"},
		{"", "garbage", "pieza", "http://127.0.0.1:8080/display?target=pieza"},
		{" http://example/display ", ":8080", "pieza", "http://example/display"},
	}
	for _, c := range cases {
		if got := callDisplayPageURL(c.configured, c.addr, c.target); got != c.want {
			t.Fatalf("callDisplayPageURL(%q, %q, %q) = %q, want %q", c.configured, c.addr, c.target, got, c.want)
		}
	}
}
