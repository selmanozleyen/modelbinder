# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

### Added

- A spec whose type is not registered yet loads the module that the ``modelbinder.components`` entry point of its
  namespace names, e.g. `[project.entry-points."modelbinder.components"] sckitflow = "sckitflow"`. Only modules
  installed packages register there are imported, never a path read from a spec. An entry point that fails to
  import raises its `ImportError`. An unknown type lists the types its namespace registers, if any
- `ComponentConfig.migrate_spec(fields, from_version=...)` converts an older spec's fields before validation. The
  default reads no older version, so bumping `version` means overriding it. Nested configs migrate independently
- `pretrained.PretrainedConfig`, the base for a config saved with its modules' weights. Its family base reads any
  saved folder; the configs nested in it stay plain `ComponentConfig`
- `PretrainedConfig.load_folder(path_or_repo_id, *, revision=None)` returns `(config, folder)`. Called on a config
  family, it requires that family and is typed as it. From the Hub it downloads only `config.json` and the weights.
  A string that is neither a local folder nor a Hub repo raises `FileNotFoundError` naming both, and a `revision`
  given for a local folder raises `ValueError`
- `PretrainedConfig.generate_model_card()` returns the `README.md` text that `save_folder` writes, or `None` for no
  card; override it to give a family's models a card with its library name and loading instructions
- `load_modules(folder, modules, *, strict=True)` loads the weights into each module of a `{name: module}` mapping,
  the one `save_folder` takes, through `safetensors.torch.load_model`. It checks the names before loading any
  weights: a name with no saved weights raises `FileNotFoundError`, and with `strict`, saved weights not in the
  mapping raise `ValueError`. `strict=False` loads a subset. It returns the `(missing, unexpected)` keys, prefixed
  with each module's name, as `load_state_dict` does
- The package ships `py.typed`
- Tutorial notebook: a linear regression saved and loaded, wrapped into `save_pretrained` / `from_pretrained`
  methods for a package's users, and renaming a field with and without reading older specs

### Changed

- Breaking: the base class `Component` is renamed `ComponentConfig`, with no alias
- Breaking: specs require a `"version"`, written from `@component(type_id, version=n)`; a spec without one, or from a
  newer version, raises. `version` is reserved like `type`. modelbinder 0.2 rejects the `version` key, so it
  cannot read exports written by 0.3
- Breaking: the module-level `pretrained.load_pretrained` is removed; use `PretrainedConfig.load_folder`, which
  returns `(config, folder)` instead of `(spec, states)`. Build the modules from the config and fill them with
  `load_modules`
- Breaking: the function `pretrained.save_pretrained(path, spec, states)` is replaced by the method
  `config.save_folder(path, modules)` of a `PretrainedConfig`, leaving the `*_pretrained` names to the methods
  packages write for their users. It takes modules (`{"module": model.module}`) instead of state dicts and writes
  each with `safetensors.torch.save_model`, so tied weights are written once instead of refused
- A save writes its files to a temporary folder inside the export and moves them into place at the end, so a save
  that fails while writing keeps the earlier one. The next save removes the temporary folder a killed save leaves
- Breaking: modelbinder no longer writes a `README.md` model card of its own; the one `generate_model_card` returns
  is written only if the folder has none
- Breaking: module names are lowercase letters, digits, `_` and `-`, so each name is one folder on every
  filesystem, the case-insensitive ones of macOS and Windows included. Exports saved with other names still load
- `to_spec` raises `PortabilityError` when its spec does not validate back, e.g. a field written under an alias it
  is not read by; it raised pydantic's `ValidationError`
- `model_copy(update=..., deep=True)` copies deeply; with an `update`, it ignored `deep`
- `Cls(**spec)` raises `TypeError` when the spec's type is not `Cls`'s own; it returned an empty instance with a
  warning. Build from a spec with `from_spec`
- `from_spec` raises pydantic's `ValidationError` for a mapping without a `type`, a `ValueError` as before
- Registering a class again under its type id, e.g. a notebook cell run twice, replaces the earlier registration
  when both have the same module and name. A type id and version set in the class body are refused; give them to
  `@component`
- `modelbinder.registry` no longer imports torch, safetensors or huggingface_hub

## [0.2.0] - 2026-11-26

### Removed

- Breaking: the module-level `registry.to_spec(config)` and `registry.parse(spec)`; use `config.to_spec()` and `Component.from_spec(spec)` (or `Family.from_spec(spec)`, which also checks the family)
- Breaking: `@component(..., builds=Impl)` and `registry.config_of`; what a config builds is typed by its `build` return annotation

## [0.1.0] - 2026-11-25

### Changed

- Breaking: scfit is renamed modelbinder: `scfit.registry` is `modelbinder.registry` and `scfit.pretrained` is `modelbinder.pretrained`. New model cards say `library_name: modelbinder`; cards written by scfit still load
- Breaking: the data layer `scfit.data` moved to its own package, [boundannbatch](https://github.com/theislab/boundannbatch): `from scfit.data import Loader` is now `from boundannbatch import Loader`. modelbinder no longer depends on annbatch, anndata or zarrs

## [0.0.14] - 2026-11-25

### Added

- `scfit.data.open_adata(path, *refs, uns_keys=...)` opens a `.zarr` or `.h5ad` store with exactly the parts the `anndata.acc` references name: `A.X`, `A.layers[k]`, `A.obsm[k]` (arrays, on disk for zarr), `A.obs[col]` and `A.obs.index`. A `.h5ad` file's arrays are read into memory and the file is closed

### Changed

- Breaking: array locations are `anndata.acc` references instead of loc strings. `Stream(reps=...)` is required (no default: `A.X` is never implied) and takes `A.X`, `A.layers[k]` or `A.obsm[k]`, or a sequence of them, and rejects strings and references into an array. Batches from `Loader` and `EvalLoader` are keyed by these references: `batch["primary"][A.obsm["X_pca"]]`. Migrate `"X"` to `A.X`, `"obsm/X_pca"` to `A.obsm["X_pca"]` and `"layers/k"` to `A.layers["k"]`; a config string resolves with `A.resolve("obsm.X_pca", vec=False)`. `group_by` and `match_on` stay column names
- Breaking: `open_source(src, keys=..., cols=..., uns=...)` is now `open_source(src, *refs, uns_keys=...)`, with arrays, `A.obs[col]` and `A.obs.index` as references. It also opens `.h5ad` paths, reading only the named parts
- `load_backed_adata` is removed; `open_adata` and `open_source` open zarr stores the same way
- `open_adata` and `open_source` raise one `KeyError` naming every missing rep, obs column and uns key, with what the store has, instead of failing on the first lookup
- annbatch is installed with its `numba` extra, which it needs to stream in-memory sparse arrays such as a `.h5ad` X
- A source whose files hold a rep on disk in some (zarr) and in memory in others (`.h5ad`, in-memory AnnData) raises, since annbatch streams one kind per source; `.h5ad` is always read into memory
- `open_adata(..., missing="skip")` leaves out the parts a store lacks instead of raising, for a dataset whose files each hold some of them
- An annbatch `DatasetCollection` root is refused in a list of paths too, and obs columns come back in the requested order

## [0.0.13] - 2026-10-26

### Changed

- The `cuda12` extra is replaced by `cupy-cuda12` and `cupy-cuda13`, which install annbatch's extras of the same name (cupy with its CUDA toolkit wheels); pick the one matching your CUDA major

## [0.0.12] - 2026-10-26

### Added

- `batch["rows"]`: `Loader` and `EvalLoader` batches name the global rows each stream read (`{stream: int64 rows}`, the source's files concatenated in order), aligned with its reps

### Changed

- Link names `leaves`, `leaf` and `rows` are reserved, like `primary`

## [0.0.11] - 2026-10-19

### Added

- `Stream(group_by=())`: every cell is one group, whose leaf is `()`, for unconditional streams (no grouping column needed)

## [0.0.10] - 2026-10-19

### Added

- `data.obs_columns` and `data.open_source` are public: obs columns of one AnnData or several read as one dataset, and zarr stores opened backed. `open_source` (and `load_backed_adata`) take `uns=` to read named `.uns` entries

### Fixed

- Several AnnData in one source with different categories in a grouping column no longer fail to load (the categories are unioned)

### Changed

- annbatch `>=0.3.1` replaces the `==0.2.1` pin and the shim over it (vendored samplers and a patched `Loader.__iter__`): the primary samples with annbatch's `ClassSampler`, links with a new `BoundClassSampler` built on it, and each batch's group is read from the leaf the loaders carry as obs

## [0.0.9] - 2026-10-19

### Added

- `pretrained.save_pretrained` / `load_pretrained`: a spec with its weights as `config.json` plus `<name>/model.safetensors`, in the Hugging Face Hub layout; `load_pretrained` also takes a Hub repo id. torch, safetensors and huggingface-hub are now dependencies

### Removed

- Spec versions: a spec is `{"type": type_id, **fields}`, and `@component` takes no `version`/`versions`. Specs written with a `"version"` key no longer load; a saved spec reads back under the package versions that wrote it

## [0.0.8] - 2026-10-02

### Added

- `registry` on pydantic: a `Component` is a frozen pydantic model, and a spec is `{"type": type_id, "version": n, **fields}` JSON. `@component(type_id, version=, versions=)` registers it; a field typed as a family base parses any registered member, so families stay open to other packages, and each member is written with its own fields
- `@component(type_id, builds=Impl)` links a config to its implementation (`registry.config_of`)
- `data.SamplerParams`: a small model of the sampler settings, passed as `sampler=` (or a plain mapping) to `Loader` and `Loader.from_paths`, with per-stream overrides in `stream_samplers=`

### Removed

- cattrs and attrs
- The `{type, version, config}` envelope
- `registry.register_live`: anything a spec cannot hold (a live object, or a value that does not read back) raises `PortabilityError` when the spec is written
- `registry.build`, `Component.build` and `Component.build_spec`: each family declares its own typed `build`
- `data.SamplerKwargs`, the `batch_size` / `chunk_size` / `preload_nchunks` keywords, and sampler settings on `Stream`: pass `sampler=` / `stream_samplers=` to the loader

### Fixed

- `registry`: components inside `dict`, `list` and `tuple` fields keep their type through `to_spec` / `parse` ([#14](https://github.com/theislab/scfit/issues/14))
