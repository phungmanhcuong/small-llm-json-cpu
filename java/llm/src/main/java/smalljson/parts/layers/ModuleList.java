package smalljson.parts.layers;

import java.util.AbstractMap;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Map;

/** A list of parts, named 0, 1, 2, ... (model.layers.0, model.layers.1, ...). */
public final class ModuleList<T extends Module> extends Module implements Iterable<T> {
    private final List<T> items = new ArrayList<>();

    public ModuleList(List<T> items) {
        this.items.addAll(items);
    }

    @Override
    public List<Map.Entry<String, Module>> namedChildren() {
        List<Map.Entry<String, Module>> children = new ArrayList<>();
        for (int i = 0; i < items.size(); i++) {
            children.add(new AbstractMap.SimpleEntry<>(Integer.toString(i), items.get(i)));
        }
        return children;
    }

    public T get(int index) {
        return items.get(index);
    }

    public int size() {
        return items.size();
    }

    @Override
    public Iterator<T> iterator() {
        return items.iterator();
    }
}
