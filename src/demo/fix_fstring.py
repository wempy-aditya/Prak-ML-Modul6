import re

# Read the file
with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find all instances of {variable:.2f} inside f-strings within HTML
# Pattern: look for confidence:.2f or similar patterns
pattern = r'(\{[a-z_]+):\.(\df)\}'

# Replace with temporary variable approach
# We need to find lines like: <div class="confidence-value">Confidence: {confidence:.2f}%</div>
# And add a line before the st.markdown that creates confidence_str

# Split into lines for processing
lines = content.split('\n')
new_lines = []
i = 0

while i < len(lines):
    line = lines[i]
    
    # Check if line contains the problematic pattern
    if ':.2f}' in line and 'confidence' in line.lower() and 'st.markdown' not in line:
        # Look back to find the st.markdown call
        j = i - 1
        while j >= 0 and 'st.markdown(f"""' not in lines[j]:
            j -= 1
        
        # Insert confidence_str line before st.markdown if not already there
        if j >= 0:
            # Check if confidence_str already exists
            has_conf_str = False
            for k in range(max(0, j-5), j):
                if 'confidence_str' in lines[k]:
                    has_conf_str = True
                    break
            
            if not has_conf_str:
                # Get the indentation
                indent = len(lines[j]) - len(lines[j].lstrip())
                # Insert the line
                new_lines.insert(len(new_lines) - (i - j), ' ' * indent + 'confidence_str = f"{confidence:.2f}"')
        
        # Replace the pattern in current line
        line = line.replace('{confidence:.2f}', '{confidence_str}')
    
    new_lines.append(line)
    i += 1

# Write back
with open('app.py', 'w', encoding='utf-8') as f:
    f.write('\n'.join(new_lines))

print("Fixed all f-string formatting issues!")
