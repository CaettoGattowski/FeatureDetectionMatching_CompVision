from src.part2.dataset import load_sequences

sequences = load_sequences()

print("Total sequences:", len(sequences))

for sequence in sequences[:5]:
    print(sequence["name"], sequence["type"], len(sequence["images"]), sequence["images"][0].shape)

illumination = [s for s in sequences if s["type"] == "illumination"]

viewpoint = [s for s in sequences if s["type"] == "viewpoint"]

print("Illumination:", len(illumination))
print("Viewpoint:", len(viewpoint))
