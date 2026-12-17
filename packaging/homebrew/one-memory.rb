# Template of the Homebrew formula for OneMemory. The published copy is
# Formula/one-memory.rb in github.com/zf0x00/homebrew-tap, which users get with:
#   brew install zf0x00/tap/one-memory
# A release tarball can't hold its own hash, so only the tap copy carries the
# real sha256. For a new release, update url, then set sha256 to the output of:
#   curl -sL <url> | shasum -a 256
class OneMemory < Formula
  include Language::Python::Virtualenv

  desc "Persistent cross-harness memory for Antigravity, Claude Code and Codex"
  homepage "https://github.com/zf0x00/one-memory"
  url "https://github.com/zf0x00/one-memory/archive/refs/tags/v0.7.1.tar.gz"
  sha256 "REPLACE_WITH_SHA256_OF_THE_V0.7.1_TARBALL"
  license "MIT"
  head "https://github.com/zf0x00/one-memory.git", branch: "main"

  # zvec and onnxruntime publish no wheels for Python 3.14 yet.
  depends_on "python@3.12"

  # tokenizers and py_rust_stemmers wheels carry @rpath install names with no
  # header padding, so Homebrew cannot rewrite them. Leave them as built.
  preserve_rpath

  def install
    # The harness hooks run plugin/scripts/hook.sh, which finds the
    # interpreter at <root>/.venv and the code at <root>/src.
    libexec.install "src", "plugin", "pyproject.toml", "README.md", "LICENSE"
    venv = libexec/".venv"
    python = formula_opt_bin("python@3.12")/"python3.12"
    virtualenv_create(venv, python, system_site_packages: false)

    # The core is stdlib only. Vector search is optional and ships as
    # binary wheels, so pip installs it directly, pinned to the versions
    # the 0.7 benchmarks ran on. If that fails, keep FTS5-only mode.
    (buildpath/"constraints.txt").write <<~EOS
      zvec==0.8.1
      fastembed==0.9.1
    EOS
    vector_ok = quiet_system python, "-m", "pip", "--python=#{venv}/bin/python", "install",
                             "--disable-pip-version-check", "--constraint", buildpath/"constraints.txt",
                             "zvec>=0.8.1", "fastembed>=0.9.0"
    opoo "Vector packages failed to install; OneMemory will run in FTS5-only mode." unless vector_ok

    # Use the stable opt path, not this versioned keg: `brew upgrade`
    # deletes the keg, and harness configs must keep pointing at a live path.
    (bin/"one-memory").write <<~SH
      #!/bin/sh
      export ONE_MEMORY_REPO_ROOT="#{opt_libexec}"
      export PYTHONPATH="#{opt_libexec}/src${PYTHONPATH:+:$PYTHONPATH}"
      exec "#{opt_libexec}/.venv/bin/python" -m one_memory.cli "$@"
    SH
  end

  def caveats
    <<~EOS
      Connect OneMemory to the harnesses you use (detects Antigravity,
      Claude Code and Codex), then restart them:
        one-memory install

      Optionally import past sessions:
        one-memory import

      Before `brew uninstall one-memory`, remove the hooks:
        one-memory uninstall --harness all
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/one-memory --version")

    ENV["ONE_MEMORY_GEMINI_HOME"] = (testpath/".gemini").to_s
    system bin/"one-memory", "install", "--harness", "claude"
    settings = (testpath/".claude/settings.json").read
    assert_match "#{opt_libexec}/plugin/scripts/hook.sh", settings
    refute_match HOMEBREW_CELLAR.to_s, settings
  end
end
