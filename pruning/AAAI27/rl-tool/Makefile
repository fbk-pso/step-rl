.PHONY: install clean build uninstall

install: uninstall
	python3 -m pip install tamerlite/rustamer/
	python3 -m pip install tamerlite/
	python3 -m pip install tamerlite4rl/rustamer4rl/
	python3 -m pip install tamerlite4rl/
	python3 -m pip install .

build:
	cd tamerlite/rustamer && python3 -m maturin build -r
	cd tamerlite4rl/rustamer4rl && python3 -m maturin build -r

# Uninstall the packages
uninstall:
	python3 -m pip uninstall -y rustamer tamerlite rustamer4rl tamerlite4rl rltool

# Clean build artifacts
clean:
	cd tamerlite/rustamer && cargo clean
	rm -rf tamerlite/rustamer/target/
	cd tamerlite4rl/rustamer4rl && cargo clean
	rm -rf tamerlite4rl/rustamer4rl/target/

# Show help
help:
	@echo "Available targets:"
	@echo "  install    - Build and install the packages"
	@echo "  build      - Build the Rust crates"
	@echo "  uninstall  - Uninstall the packages"
	@echo "  clean      - Clean build artifacts"
	@echo "  help       - Show this help message"
