import os
from flask import Flask, render_template, request
from flask_socketio import SocketIO, emit, join_room

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-this'
socketio = SocketIO(app, cors_allowed_origins="*")

# In‑memory storage: room_id -> { users: {}, actions: [], teacher: sid }
rooms = {}

def get_room_id():
    """Extract room from request (default 'default')."""
    return request.args.get('room', 'default')

def emit_user_list(room_id):
    """Send updated user list to all in room."""
    if room_id not in rooms:
        return
    users = rooms[room_id]['users']
    user_list = [{'id': sid, 'name': data['name'], 'role': data['role']} for sid, data in users.items()]
    emit('user_list', user_list, room=room_id)

def emit_cursors(room_id):
    """Broadcast all cursor positions to everyone."""
    if room_id not in rooms:
        return
    cursors = {}
    for sid, data in rooms[room_id]['users'].items():
        if data.get('cursor'):
            cursors[sid] = data['cursor']
    emit('cursors', cursors, room=room_id)

@app.route('/')
def index():
    return "Welcome to the Collaborative Whiteboard. Go to /teacher or /student"

@app.route('/teacher')
def teacher():
    room = request.args.get('room', 'default')
    return render_template('whiteboard.html', role='teacher', room=room)

@app.route('/student')
def student():
    room = request.args.get('room', 'default')
    return render_template('whiteboard.html', role='student', room=room)

@socketio.on('connect')
def handle_connect():
    role = request.args.get('role', 'student')
    room_id = get_room_id()
    join_room(room_id)

    # Initialize room if new
    if room_id not in rooms:
        rooms[room_id] = {
            'users': {},
            'actions': [],       # list of all drawing actions
            'teacher': None
        }

    # Register user
    sid = request.sid
    name = f"User_{sid[:4]}"
    rooms[room_id]['users'][sid] = {
        'name': name,
        'role': role,
        'cursor': None
    }
    if role == 'teacher' and rooms[room_id]['teacher'] is None:
        rooms[room_id]['teacher'] = sid

    # Send existing drawings to new user
    teacher_actions = [a for a in rooms[room_id]['actions'] if a['board'] == 'teacher']
    student_actions = [a for a in rooms[room_id]['actions'] if a['board'] == 'student']
    emit('load_board', {
        'teacher_actions': teacher_actions,
        'student_actions': student_actions
    })

    # Notify others
    emit_user_list(room_id)

@socketio.on('disconnect')
def handle_disconnect():
    sid = request.sid
    for room_id, room in list(rooms.items()):
        if sid in room['users']:
            del room['users'][sid]
            if room.get('teacher') == sid:
                room['teacher'] = None
            emit_user_list(room_id)
            emit_cursors(room_id)
            if not room['users']:    # clean empty rooms
                del rooms[room_id]
            break

# ----- Drawing events -----
@socketio.on('draw_teacher')
def handle_draw_teacher(data):
    room_id = get_room_id()
    data['board'] = 'teacher'
    rooms[room_id]['actions'].append(data)
    emit('draw_teacher', data, room=room_id, include_self=False)

@socketio.on('draw_student')
def handle_draw_student(data):
    room_id = get_room_id()
    data['board'] = 'student'
    rooms[room_id]['actions'].append(data)
    emit('draw_student', data, room=room_id, include_self=False)

# ----- Undo / Clear -----
@socketio.on('undo')
def handle_undo(data):
    room_id = get_room_id()
    board = data['board']  # 'teacher' or 'student'
    actions = rooms[room_id]['actions']
    # Remove the last action of that board
    for i in range(len(actions)-1, -1, -1):
        if actions[i]['board'] == board:
            del actions[i]
            break
    emit('undo', {'board': board}, room=room_id, include_self=False)

@socketio.on('clear')
def handle_clear(data):
    room_id = get_room_id()
    board = data['board']
    rooms[room_id]['actions'] = [a for a in rooms[room_id]['actions'] if a['board'] != board]
    emit('clear', {'board': board}, room=room_id, include_self=False)

# ----- Chat -----
@socketio.on('chat_message')
def handle_chat(data):
    room_id = get_room_id()
    user = rooms[room_id]['users'].get(request.sid, {}).get('name', 'Anonymous')
    emit('chat_message', {'user': user, 'msg': data['msg']}, room=room_id)

# ----- Cursor tracking -----
@socketio.on('cursor_move')
def handle_cursor(data):
    room_id = get_room_id()
    sid = request.sid
    if room_id in rooms and sid in rooms[room_id]['users']:
        rooms[room_id]['users'][sid]['cursor'] = data
        emit_cursors(room_id)

if __name__ == '__main__':
    # Use eventlet for better WebSocket performance (install with pip)
    socketio.run(app, debug=True, host='0.0.0.0', port=5000, allow_unsafe_werkzeug=True)