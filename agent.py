import random
import math
from collections import deque

# ╔══════════════════════════════════════════════════════════════════╗
# ║                     BOMBERLAND AI — BubuChacha                   ║
# ║     Hybrid Rule-based + Paranoid Simultaneous Minimax            ║
# ╚══════════════════════════════════════════════════════════════════╝

class MiniState:
    def __init__(self, grid, agents, bombs):
        self.grid   = grid
        self.agents = agents
        self.bombs  = bombs


class Agent:
    MOVES = {0: (0, 0), 1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
    MINIMAX_DEPTH   = 2
    MINIMAX_TRIGGER = 5
    LATE_GAME_STEP  = 450
    SCORE_WIN    =  1000
    SCORE_LOSE   = -1000
    SCORE_DANGER =  -150
    SCORE_ESCAPE =    15
    
    # Để các biến này có thể thay đổi linh hoạt theo tính cách đối thủ
    SCORE_TRAP   =   -100  
    SCORE_RADIUS =    20
    SCORE_DIST   =    -5
    team_id = "BubuChacha"

    def __init__(self, agent_id: int):
        self.agent_id    = int(agent_id)
        self.step        = 0
        self.pos_history = deque(maxlen=20)
        self.en_prof     = {} # Lưu trữ hồ sơ đối thủ (Opponent Profiling)

    def act(self, obs):
        self.step += 1
        grid    = obs["map"]
        players = obs["players"]
        bombs   = obs["bombs"]
        
        if self.agent_id >= len(players) or players[self.agent_id][2] != 1:
            return 0
            
        my_x, my_y, _, bombs_left, bomb_bonus = players[self.agent_id]
        my_pos      = (int(my_x), int(my_y))
        bomb_radius = max(1, int(bomb_bonus) + 1)
        bombs_left  = int(bombs_left)
        bomb_positions = {(int(b[0]), int(b[1])) for b in bombs}
        
        enemies = [
            (int(p[0]), int(p[1]))
            for i, p in enumerate(players)
            if i != self.agent_id and p[2] == 1
        ]
        
        blocked = set(bomb_positions)
        blocked.discard(my_pos)
        
        # ─── 1. LẬP HỒ SƠ TÍNH CÁCH ĐỐI THỦ (OPPONENT PROFILING) ────────
        for i, p in enumerate(players):
            if i == self.agent_id or p[2] != 1: continue
            
            # Khởi tạo dữ liệu nếu chưa có
            if i not in self.en_prof:
                self.en_prof[i] = {'b_cnt': 0, 'lb': int(p[3]), 'sty': 'TACTICAL'}
            
            # Theo dõi số bom đã sử dụng
            cb = int(p[3])
            if cb < self.en_prof[i]['lb']:
                self.en_prof[i]['b_cnt'] += 1
            self.en_prof[i]['lb'] = cb
            
            # Phân tích hành vi
            bc = self.en_prof[i]['b_cnt']
            if bc >= 2 and self.step < 40:
                self.en_prof[i]['sty'] = 'AGGRO'      # Đặt bom nhiều từ sớm -> Hung hăng
            elif self.step > 80 and bc < 2:
                self.en_prof[i]['sty'] = 'COWARD'     # Ít đặt bom -> Nhát cáy
            else:
                self.en_prof[i]['sty'] = 'TACTICAL'   # Cân bằng / Điềm tĩnh farm đồ

        # ─── 2. TÌM MỤC TIÊU ƯU TIÊN VÀ SETUP ĐỘI HÌNH ──────────────────
        tgt_id, min_wt = None, math.inf
        
        for i, p in enumerate(players):
            if i == self.agent_id or p[2] != 1: continue
            d = abs(my_pos[0] - int(p[0])) + abs(my_pos[1] - int(p[1]))
            sty = self.en_prof[i]['sty']
            
            # Tính điểm ưu tiên (wt càng thấp càng bị nhắm mục tiêu)
            wt = d
            if sty == 'TACTICAL': wt -= 15 # Ưu tiên số 1: Giết bot farm đồ
            elif sty == 'AGGRO':  wt += 5  # Tránh giao tranh trực diện với bot hung hăng
            elif sty == 'COWARD': wt += 20 # Bỏ qua bot nhát cáy để tính sau
            
            if wt < min_wt:
                min_wt, tgt_id = wt, i

        # Khôi phục trọng số về mặc định ban đầu
        self.SCORE_RADIUS = 20
        self.SCORE_DIST   = -5
        self.SCORE_TRAP   = -100

        # Áp dụng chiến thuật tùy theo con mồi bị khóa mục tiêu
        if tgt_id is not None:
            sty = self.en_prof[tgt_id]['sty']
            if sty == 'AGGRO':
                self.SCORE_DIST = -15  # Giữ khoảng cách an toàn, tránh ôm bom
                self.SCORE_TRAP = -300 # Phạt nặng đường lui để chờ nó tự bóp
            elif sty == 'TACTICAL':
                self.SCORE_RADIUS = 100 # Ép đua tốc độ farm đồ đè lại Tactical
                self.SCORE_TRAP = -150
            elif sty == 'COWARD':
                self.SCORE_DIST = -1   # Rượt sát ván
        # ────────────────────────────────────────────────────────────────

        danger_soon, danger_now = self._danger_tiles(grid, bombs, players)
        valid_actions = self._valid_actions(grid, my_pos, blocked)
        
        self.pos_history.append(my_pos)
        is_looping = self.pos_history.count(my_pos) > 2

        # P1: escape danger
        if my_pos in danger_now or my_pos in danger_soon:
            escape = self._best_escape_action(grid, my_pos, blocked, danger_now, danger_soon)
            if escape is None:
                loose = [
                    a for a in valid_actions
                    if a != 0 and self._next_pos(my_pos, a) not in danger_now
                ]
                escape = random.choice(loose) if loose else None
            return escape if escape is not None else 0

        # Phá vòng lặp
        safe_moves = [
            a for a in valid_actions
            if self._next_pos(my_pos, a) not in danger_soon
        ]
        if is_looping and safe_moves:
            return min(
                safe_moves,
                key=lambda a: self.pos_history.count(self._next_pos(my_pos, a))
            )

        # LATE GAME RUSH
        if self.step >= 400:
            item_tiles = self._item_tiles(grid)
            if item_tiles:
                move = self._move_to_targets(grid, my_pos, item_tiles, blocked, danger_soon)
                if move is not None: return move
            
            box_spots = self._box_bomb_spots(grid, blocked)
            if bombs_left > 0 and my_pos not in bomb_positions and my_pos in box_spots:
                if self._can_escape_after_placing(grid, my_pos, blocked, danger_soon, bomb_radius):
                    return 5 
            if box_spots:
                move = self._move_to_targets(grid, my_pos, box_spots, blocked, danger_soon)
                if move is not None: return move

        # P2: collect items
        item_tiles = self._item_tiles(
            grid,
            prefer_capacity=bombs_left <= 1,
            prefer_radius=int(bomb_bonus) <= 1,
        )
        if item_tiles:
            move = self._move_to_targets(grid, my_pos, item_tiles, blocked, danger_soon)
            if move is not None:
                return move

        # P3: minimax when enemy is close
        # Thay vì đánh kẻ gần nhất, Bot sẽ dồn sát thủ vào kẻ bị ưu tiên (tgt_id)
        if enemies and my_pos not in danger_soon:
            if tgt_id is not None:
                ex   = int(players[tgt_id][0])
                ey   = int(players[tgt_id][1])
                dist = abs(my_pos[0] - ex) + abs(my_pos[1] - ey)
                if dist <= self.MINIMAX_TRIGGER:
                    mm_action = self._minimax_action(obs, tgt_id)
                    if mm_action is not None:
                        return mm_action

        # P4: place bomb
        is_1v1 = (len(enemies) == 1)
        if bombs_left > 0 and my_pos not in bomb_positions:
            if len(bombs) > 0:
                chain_val = self._chain_bomb_value(
                    grid, my_pos, bombs, players, enemies, bomb_radius
                )
                if chain_val > 0 and self._can_escape_after_placing(
                    grid, my_pos, blocked, danger_soon, bomb_radius
                ):
                    return 5
            if enemies and self._enemy_in_corridor_trap(
                grid, my_pos, enemies, bomb_radius
            ) and self._can_escape_after_placing(
                grid, my_pos, blocked, danger_soon, bomb_radius
            ):
                return 5
            can_hit   = self._can_bomb_hit_enemy(grid, my_pos, enemies, bomb_radius)
            boxes_hit = self._count_boxes_in_blast(grid, my_pos, bomb_radius)
            if (can_hit or boxes_hit >= 1) and self._can_escape_after_placing(
                grid, my_pos, blocked, danger_soon, bomb_radius
            ):
                return 5

        # P5 & P6: chase enemy / farm box
        def _chase_enemy():
            if not enemies:
                return None
            dead_ends       = self._dead_end_tiles(grid)
            trapped_enemies = [e for e in enemies if e in dead_ends]
            target_pool     = trapped_enemies if trapped_enemies else enemies
            target = min(
                target_pool,
                key=lambda e: self._count_escape_routes(grid, e, set(), danger_soon)
            )
            return self._move_to_targets(grid, my_pos, {target}, blocked, danger_soon)

        def _farm_box():
            box_spots = self._box_bomb_spots(grid, blocked)
            if not box_spots:
                return None
            return self._move_to_targets(grid, my_pos, box_spots, blocked, danger_soon)

        if is_1v1:
            move = _chase_enemy()
            if move is not None: return move
            move = _farm_box()
            if move is not None: return move
        else:
            move = _farm_box()
            if move is not None: return move
            move = _chase_enemy()
            if move is not None: return move

        # Fallback
        return random.choice(safe_moves) if safe_moves else 0

    # ════════════════════════════════════════════════════════════════
    # PHẦN MINIMAX
    # ════════════════════════════════════════════════════════════════

    def _minimax_action(self, obs, enemy_id):
        state = self._make_mini_state(obs, enemy_id)
        if state is None:
            return None
        
        live_enemies = sum(1 for p in obs["players"] if p[2] == 1) - 1
        depth = 3 if live_enemies == 1 else self.MINIMAX_DEPTH

        my_actions    = self._mini_valid_actions(state, player_idx=0)
        enemy_actions = self._mini_valid_actions(state, player_idx=1)

        danger = self._mini_danger_tiles(state)
        my_actions.sort(key=lambda a: (self._next_pos(state.agents[0]['pos'], a) in danger, a == 0))
        enemy_actions.sort(key=lambda a: (self._next_pos(state.agents[1]['pos'], a) in danger, a == 0))

        best_action = my_actions[0] if my_actions else None
        best_score  = -math.inf
        alpha = -math.inf
        beta = math.inf
        tt = {} 

        for my_a in my_actions:
            worst = math.inf
            local_beta = beta
            for en_a in enemy_actions:
                new_state = self._mini_simulate(state, my_action=my_a, enemy_action=en_a)
                score = self._minimax(new_state, depth - 1, alpha, local_beta, tt)
                if score < worst: worst = score
                local_beta = min(local_beta, worst)
                if worst <= alpha: break
            if worst > best_score:
                best_score  = worst
                best_action = my_a
            alpha = max(alpha, best_score)
            
        return best_action

    def _minimax(self, state, depth, alpha, beta, tt):
        my_alive    = state.agents[0]['alive']
        enemy_alive = state.agents[1]['alive']
        if depth == 0 or not my_alive or not enemy_alive:
            return self._evaluate(state)
            
        state_key = (
            state.agents[0]['pos'], 
            state.agents[1]['pos'], 
            tuple((b[0], b[1], b[2]) for b in state.bombs), 
            depth
        )
        if state_key in tt: return tt[state_key]

        my_actions    = self._mini_valid_actions(state, player_idx=0)
        enemy_actions = self._mini_valid_actions(state, player_idx=1)
        
        danger = self._mini_danger_tiles(state)
        my_actions.sort(key=lambda a: (self._next_pos(state.agents[0]['pos'], a) in danger, a == 0))
        enemy_actions.sort(key=lambda a: (self._next_pos(state.agents[1]['pos'], a) in danger, a == 0))

        best = -math.inf
        for my_a in my_actions:
            worst      = math.inf
            local_beta = beta
            for en_a in enemy_actions:
                new_state = self._mini_simulate(state, my_action=my_a, enemy_action=en_a)
                val = self._minimax(new_state, depth - 1, alpha, local_beta, tt)
                if val < worst: worst = val
                local_beta = min(local_beta, worst)
                if worst <= alpha: break
            if worst > best: best = worst
            alpha = max(alpha, best)
            if alpha >= beta: break
                
        tt[state_key] = best
        return best

    # ════════════════════════════════════════════════════════════════
    # HELPER FUNCTIONS
    # ════════════════════════════════════════════════════════════════

    def _make_mini_state(self, obs, enemy_id):
        grid    = obs["map"]
        players = obs["players"]
        bombs   = obs["bombs"]

        me = players[self.agent_id]
        if me[2] != 1: return None
        enemy = players[enemy_id]

        agents = [
            {
                'pos':        (int(me[0]),    int(me[1])),
                'radius':     max(1, int(me[4]) + 1),
                'bombs_left': int(me[3]),
                'alive':      True,
            },
            {
                'pos':        (int(enemy[0]), int(enemy[1])),
                'radius':     max(1, int(enemy[4]) + 1),
                'bombs_left': int(enemy[3]),
                'alive':      bool(enemy[2]),
            },
        ]

        mini_bombs = []
        for b in bombs:
            bx, by = int(b[0]), int(b[1])
            timer  = int(b[2])
            owner  = int(b[3]) if len(b) > 3 else -1
            radius = max(1, int(players[owner][4]) + 1) if 0 <= owner < len(players) else 2
            if owner == self.agent_id: owner_idx = 0
            elif owner == enemy_id: owner_idx = 1
            else: owner_idx = -1
            mini_bombs.append([bx, by, timer, radius, owner_idx])

        return MiniState(grid, agents, mini_bombs)

    def _mini_simulate(self, state, my_action, enemy_action):
        grid = state.grid
        new_agents = [dict(a) for a in state.agents]
        new_bombs  = [list(b) for b in state.bombs]
        existing_bomb_pos = {(b[0], b[1]) for b in state.bombs}

        for idx, action in enumerate([my_action, enemy_action]):
            if not new_agents[idx]['alive']: continue
            pos = new_agents[idx]['pos']
            if action == 5:
                if (new_agents[idx]['bombs_left'] > 0 and pos not in existing_bomb_pos):
                    new_bombs.append([pos[0], pos[1], 7, new_agents[idx]['radius'], idx])
                    new_agents[idx]['bombs_left'] -= 1
                    existing_bomb_pos.add(pos)
            elif action in [1, 2, 3, 4]:
                dx, dy = self.MOVES[action]
                nx, ny = pos[0] + dx, pos[1] + dy
                if (self._in_bounds(grid, nx, ny)
                        and grid[nx, ny] not in [1, 2]
                        and (nx, ny) not in existing_bomb_pos):
                    new_agents[idx]['pos'] = (nx, ny)

        for b in new_bombs: b[2] -= 1
        to_explode = []
        checked    = set()
        queue = [b for b in new_bombs if b[2] <= 0]

        while queue:
            bomb = queue.pop()
            key  = (bomb[0], bomb[1])
            if key in checked: continue
            checked.add(key)
            to_explode.append(bomb)
            blast = self._blast_tiles(grid, bomb[0], bomb[1], bomb[3])
            for other in new_bombs:
                okey = (other[0], other[1])
                if okey not in checked and okey in blast:
                    queue.append(other)

        all_blast = set()
        for bomb in to_explode:
            all_blast |= self._blast_tiles(grid, bomb[0], bomb[1], bomb[3])
            owner_idx = bomb[4]
            if 0 <= owner_idx < 2:
                new_agents[owner_idx]['bombs_left'] += 1

        for agent in new_agents:
            if agent['alive'] and agent['pos'] in all_blast:
                agent['alive'] = False

        exploded_pos = {(b[0], b[1]) for b in to_explode}
        new_bombs    = [b for b in new_bombs if (b[0], b[1]) not in exploded_pos]
        return MiniState(grid, new_agents, new_bombs)

    def _evaluate(self, state):
        my_alive    = state.agents[0]['alive']
        enemy_alive = state.agents[1]['alive']
        if not my_alive and not enemy_alive: return 0
        if not my_alive: return self.SCORE_LOSE
        if not enemy_alive: return self.SCORE_WIN

        score = 0
        danger = self._mini_danger_tiles(state)
        my_pos    = state.agents[0]['pos']
        enemy_pos = state.agents[1]['pos']

        if my_pos in danger: score += self.SCORE_DANGER
        if enemy_pos in danger: score -= self.SCORE_DANGER

        my_escapes = self._count_escape_routes(state.grid, my_pos, set(), danger, depth=3)
        score += my_escapes * self.SCORE_ESCAPE

        enemy_escapes = self._count_escape_routes(state.grid, enemy_pos, set(), danger, depth=3)
        score += enemy_escapes * self.SCORE_TRAP

        dist   = abs(my_pos[0] - enemy_pos[0]) + abs(my_pos[1] - enemy_pos[1])
        score += dist * self.SCORE_DIST

        score += state.agents[0]['radius'] * self.SCORE_RADIUS
        score -= state.agents[1]['radius'] * self.SCORE_RADIUS

        return score

    def _mini_danger_tiles(self, state):
        danger = set()
        for b in state.bombs:
            bx, by, timer, radius, _ = b
            if timer <= 0: continue
            danger |= self._blast_tiles(state.grid, bx, by, radius)
        return danger

    def _mini_valid_actions(self, state, player_idx):
        agent = state.agents[player_idx]
        if not agent['alive']: return [0]
        pos      = agent['pos']
        grid     = state.grid
        bomb_pos = {(b[0], b[1]) for b in state.bombs}
        danger   = self._mini_danger_tiles(state)

        actions = []
        if pos not in danger: actions.append(0)
        for a in [1, 2, 3, 4]:
            dx, dy = self.MOVES[a]
            nx, ny = pos[0] + dx, pos[1] + dy
            if (self._in_bounds(grid, nx, ny) and grid[nx, ny] not in [1, 2] and (nx, ny) not in bomb_pos):
                actions.append(a)

        if agent['bombs_left'] > 0 and pos not in bomb_pos:
            new_blast = self._blast_tiles(grid, pos[0], pos[1], agent['radius'])
            combined = danger | new_blast
            can_escape = self._move_to_nearest_safe(grid, pos, set(), combined, depth=5) is not None
            if can_escape: actions.append(5)

        return actions if actions else [0]

    def _nearest_enemy_id(self, players):
        my_x = int(players[self.agent_id][0])
        my_y = int(players[self.agent_id][1])
        best_id   = None
        best_dist = math.inf
        for i, p in enumerate(players):
            if i == self.agent_id or p[2] != 1: continue
            dist = abs(my_x - int(p[0])) + abs(my_y - int(p[1]))
            if dist < best_dist:
                best_dist = dist
                best_id   = i
        return best_id

    def _next_pos(self, pos, action):
        if action == 5: 
            return pos
        dx, dy = self.MOVES[action]
        return pos[0] + dx, pos[1] + dy

    def _in_bounds(self, grid, x, y):
        return 0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]

    def _passable(self, grid, x, y):
        return self._in_bounds(grid, x, y) and grid[x, y] in [0, 3, 4]

    def _valid_actions(self, grid, my_pos, occupied):
        actions = [0]
        for a in [1, 2, 3, 4]:
            nx, ny = self._next_pos(my_pos, a)
            if self._passable(grid, nx, ny) and (nx, ny) not in occupied:
                actions.append(a)
        return actions

    def _blast_tiles(self, grid, bx, by, radius):
        tiles = {(bx, by)}
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            for r in range(1, radius + 1):
                x, y = bx + dx * r, by + dy * r
                if not self._in_bounds(grid, x, y): break
                if grid[x, y] == 1: break
                tiles.add((x, y))
                if grid[x, y] == 2: break
        return tiles

    def _danger_tiles(self, grid, bombs, players, default_radius=2):
        danger_soon = set()
        danger_now  = set()
        for b in bombs:
            bx, by, timer = int(b[0]), int(b[1]), int(b[2])
            owner  = int(b[3]) if len(b) > 3 else -1
            if timer <= 0: continue
            radius = default_radius
            if 0 <= owner < len(players):
                radius = max(1, int(players[owner][4]) + 1)
            blast = self._blast_tiles(grid, bx, by, radius)
            danger_soon |= blast
            if timer <= 1: danger_now |= blast
        return danger_soon, danger_now

    def _count_escape_routes(self, grid, pos, occupied, danger_soon, depth=4):
        q    = deque([(pos, 0)])
        seen = {pos}
        safe = 0
        while q:
            cur, d = q.popleft()
            if d > 0 and cur not in danger_soon:
                safe += 1
                if safe >= 3: return safe
            if d >= depth: continue
            for a in [1, 2, 3, 4]:
                nx, ny = self._next_pos(cur, a)
                npos   = (nx, ny)
                if npos in seen or not self._passable(grid, nx, ny): continue
                if npos in occupied: continue
                seen.add(npos)
                q.append((npos, d + 1))
        return safe

    def _chain_bomb_value(self, grid, my_pos, bombs, players, enemies, my_radius):
        bomb_map = {}
        for b in bombs:
            bx, by = int(b[0]), int(b[1])
            owner  = int(b[3]) if len(b) > 3 else -1
            r = max(1, int(players[owner][4]) + 1) if 0 <= owner < len(players) else 2
            bomb_map[(bx, by)] = r
        my_blast = self._blast_tiles(grid, my_pos[0], my_pos[1], my_radius)
        combined = set(my_blast)
        chained  = False
        triggered = set()
        queue    = [(my_pos[0], my_pos[1], my_radius)]

        while queue:
            bx, by, brad = queue.pop(0)
            blast = self._blast_tiles(grid, bx, by, brad)
            for bkey, br in bomb_map.items():
                if bkey not in triggered and bkey in blast:
                    triggered.add(bkey)
                    combined |= self._blast_tiles(grid, bkey[0], bkey[1], br)
                    queue.append((bkey[0], bkey[1], br))
                    chained = True

        if not chained: return 0
        value = 0
        for ex, ey in enemies:
            if (ex, ey) in combined: value += 3
        for tx, ty in combined - my_blast:
            if grid[tx, ty] == 2: value += 1
        return value

    def _best_escape_action(self, grid, my_pos, occupied, danger_now, danger_soon):
        best_action = None
        best_score  = -(10 ** 9)
        for a in self._valid_actions(grid, my_pos, occupied):
            if a == 0: continue
            npos = self._next_pos(my_pos, a)
            if npos in danger_now: continue
            score = 0
            if npos not in danger_soon: score += 6
            score += self._count_escape_routes(grid, npos, occupied, danger_soon, depth=3)
            if score > best_score:
                best_score  = score
                best_action = a
        return best_action

    def _move_to_targets(self, grid, start, targets, occupied, danger_soon):
        if not targets: return None
        q    = deque([(start, None)])
        seen = {start}
        while q:
            pos, first_action = q.popleft()
            if pos in targets and first_action is not None: return first_action
            for a in [1, 2, 3, 4]:
                nx, ny = self._next_pos(pos, a)
                npos   = (nx, ny)
                if npos in seen: continue
                if not self._passable(grid, nx, ny): continue
                if npos in occupied and npos not in targets: continue
                if npos in danger_soon: continue
                seen.add(npos)
                next_action = a if first_action is None else first_action
                q.append((npos, next_action))
        return None

    def _can_bomb_hit_enemy(self, grid, my_pos, enemies, radius):
        blast = self._blast_tiles(grid, my_pos[0], my_pos[1], radius)
        return any((ex, ey) in blast for ex, ey in enemies)

    def _move_to_nearest_safe(self, grid, start, occupied, danger, depth=10):
        q    = deque([(start, 0, None)])
        seen = {start}
        while q:
            pos, d, first_action = q.popleft()
            if pos not in danger and d > 0: return first_action
            if d >= depth: continue
            for a in [1, 2, 3, 4]:
                nx, ny = self._next_pos(pos, a)
                npos   = (nx, ny)
                if not self._passable(grid, nx, ny) or npos in occupied or npos in seen: continue
                seen.add(npos)
                next_action = a if first_action is None else first_action
                q.append((npos, d + 1, next_action))
        return None

    def _can_escape_after_placing(self, grid, my_pos, occupied, danger_soon, bomb_radius):
        my_blast = self._blast_tiles(grid, my_pos[0], my_pos[1], bomb_radius)
        combined = set(danger_soon) | my_blast
        return self._move_to_nearest_safe(grid, my_pos, occupied, combined) is not None

    def _count_boxes_in_blast(self, grid, my_pos, radius):
        return sum(1 for x, y in self._blast_tiles(grid, my_pos[0], my_pos[1], radius) if grid[x, y] == 2)

    def _box_bomb_spots(self, grid, occupied):
        spots = set()
        for x in range(grid.shape[0]):
            for y in range(grid.shape[1]):
                if grid[x, y] != 2: continue
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy
                    if self._passable(grid, nx, ny) and (nx, ny) not in occupied:
                        spots.add((nx, ny))
        return spots

    def _enemy_in_corridor_trap(self, grid, my_pos, enemies, bomb_radius):
        my_blast = self._blast_tiles(grid, my_pos[0], my_pos[1], bomb_radius)
        for ex, ey in enemies:
            if (ex, ey) not in my_blast: continue
            has_escape = any(
                self._passable(grid, ex + dx, ey + dy) and (ex + dx, ey + dy) not in my_blast
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]
            )
            if not has_escape: return True
        return False

    def _dead_end_tiles(self, grid):
        dead_ends = set()
        for x in range(grid.shape[0]):
            for y in range(grid.shape[1]):
                if not self._passable(grid, x, y): continue
                free_neighbors = sum(
                    1 for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    if self._passable(grid, x + dx, y + dy)
                )
                if free_neighbors == 1: dead_ends.add((x, y))
        return dead_ends

    def _item_tiles(self, grid, prefer_capacity=False, prefer_radius=False):
        preferred = set()
        if prefer_radius: preferred.add(3)
        if prefer_capacity: preferred.add(4)
        preferred_tiles = {
            (x, y) for x in range(grid.shape[0]) for y in range(grid.shape[1]) if grid[x, y] in preferred
        }
        if preferred_tiles: return preferred_tiles
        return {
            (x, y) for x in range(grid.shape[0]) for y in range(grid.shape[1]) if grid[x, y] in [3, 4]
        }
