package vision

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"regexp"
	"strings"
)

const (
	ProfileOrange = "orange"
	ProfileGrey   = "grey"
)

var (
	catIDPattern    = regexp.MustCompile(`^[a-z0-9-]{1,32}$`)
	catColorPattern = regexp.MustCompile(`^#[0-9a-fA-F]{6}$`)
	reservedCatIDs  = map[string]bool{catGeneric: true, "none": true}
)

// Cat is one identified cat. Profile is the coat colour the detector can tell
// apart, so each profile holds at most one cat.
type Cat struct {
	ID      string `json:"id"`
	Name    string `json:"name"`
	Profile string `json:"profile"`
	Color   string `json:"color,omitempty"`
	Photo   string `json:"photo,omitempty"`
}

type CatRegistry struct {
	cats []Cat
	byID map[string]Cat
}

func NewCatRegistry(cats []Cat) (*CatRegistry, error) {
	r := &CatRegistry{byID: make(map[string]Cat, len(cats))}
	profiles := make(map[string]string, len(cats))
	for _, c := range cats {
		c.ID = strings.ToLower(strings.TrimSpace(c.ID))
		c.Name = strings.TrimSpace(c.Name)
		switch {
		case !catIDPattern.MatchString(c.ID) || reservedCatIDs[c.ID]:
			return nil, fmt.Errorf("cat id %q: use 1-32 chars a-z, 0-9 or '-', not %q or \"none\"", c.ID, catGeneric)
		case c.Name == "":
			return nil, fmt.Errorf("cat %q: name is required", c.ID)
		case c.Profile != ProfileOrange && c.Profile != ProfileGrey:
			return nil, fmt.Errorf("cat %q: profile must be %q or %q", c.ID, ProfileOrange, ProfileGrey)
		case c.Color != "" && !catColorPattern.MatchString(c.Color):
			return nil, fmt.Errorf("cat %q: color must look like #rrggbb", c.ID)
		}
		if _, dup := r.byID[c.ID]; dup {
			return nil, fmt.Errorf("cat %q: duplicated id", c.ID)
		}
		if other, taken := profiles[c.Profile]; taken {
			return nil, fmt.Errorf("cats %q and %q share profile %q", other, c.ID, c.Profile)
		}
		profiles[c.Profile] = c.ID
		r.cats = append(r.cats, c)
		r.byID[c.ID] = c
	}
	return r, nil
}

// LoadCats reads the cats file. A missing file means no identified cats: every
// detection is reported as a generic cat.
func LoadCats(path string) (*CatRegistry, error) {
	if strings.TrimSpace(path) == "" {
		return NewCatRegistry(nil)
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return NewCatRegistry(nil)
	}
	if err != nil {
		return nil, fmt.Errorf("read cats: %w", err)
	}
	var file struct {
		Cats []Cat `json:"cats"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("parse cats: %w", err)
	}
	return NewCatRegistry(file.Cats)
}

func (r *CatRegistry) List() []Cat {
	if r == nil {
		return nil
	}
	return append([]Cat(nil), r.cats...)
}

func (r *CatRegistry) IDs() []string {
	if r == nil {
		return nil
	}
	ids := make([]string, len(r.cats))
	for i, c := range r.cats {
		ids[i] = c.ID
	}
	return ids
}

func (r *CatRegistry) Get(id string) (Cat, bool) {
	if r == nil {
		return Cat{}, false
	}
	c, ok := r.byID[strings.ToLower(strings.TrimSpace(id))]
	return c, ok
}
