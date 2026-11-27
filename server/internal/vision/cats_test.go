package vision

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func writeCats(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "cats.json")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestLoadCats(t *testing.T) {
	path := writeCats(t, `{"cats":[
		{"id":"Luna","name":" Luna ","profile":"orange","color":"#f97316","photo":"/srv/luna.png"},
		{"id":"milo","name":"Milo","profile":"grey"}]}`)
	r, err := LoadCats(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := r.IDs(); !reflect.DeepEqual(got, []string{"luna", "milo"}) {
		t.Fatalf("ids: %v", got)
	}
	luna, ok := r.Get(" LUNA ")
	if !ok || luna.Name != "Luna" || luna.Photo != "/srv/luna.png" || luna.Color != "#f97316" {
		t.Fatalf("get: %+v %v", luna, ok)
	}
}

func TestLoadCatsMissingOrEmptyPathMeansNoCats(t *testing.T) {
	for _, path := range []string{"", filepath.Join(t.TempDir(), "absent.json")} {
		r, err := LoadCats(path)
		if err != nil || len(r.IDs()) != 0 {
			t.Fatalf("%q: %v %v", path, r.IDs(), err)
		}
	}
}

func TestLoadCatsRejectsInvalidConfig(t *testing.T) {
	cases := map[string]string{
		"bad json":       `{`,
		"reserved id":    `{"cats":[{"id":"gato","name":"G","profile":"orange"}]}`,
		"bad id":         `{"cats":[{"id":"a b","name":"A","profile":"orange"}]}`,
		"no name":        `{"cats":[{"id":"a","profile":"orange"}]}`,
		"bad profile":    `{"cats":[{"id":"a","name":"A","profile":"black"}]}`,
		"bad color":      `{"cats":[{"id":"a","name":"A","profile":"orange","color":"red"}]}`,
		"duplicated id":  `{"cats":[{"id":"a","name":"A","profile":"orange"},{"id":"a","name":"B","profile":"grey"}]}`,
		"shared profile": `{"cats":[{"id":"a","name":"A","profile":"grey"},{"id":"b","name":"B","profile":"grey"}]}`,
	}
	for name, body := range cases {
		if _, err := LoadCats(writeCats(t, body)); err == nil {
			t.Errorf("%s: expected error", name)
		}
	}
}

func TestNilRegistryIsEmpty(t *testing.T) {
	var r *CatRegistry
	if r.IDs() != nil || r.List() != nil {
		t.Fatal("nil registry should be empty")
	}
	if _, ok := r.Get("luna"); ok {
		t.Fatal("nil registry should not find cats")
	}
}

func TestLoadCatsErrorMentionsCat(t *testing.T) {
	_, err := LoadCats(writeCats(t, `{"cats":[{"id":"luna","name":"Luna","profile":"blue"}]}`))
	if err == nil || !strings.Contains(err.Error(), "luna") {
		t.Fatalf("err: %v", err)
	}
}
