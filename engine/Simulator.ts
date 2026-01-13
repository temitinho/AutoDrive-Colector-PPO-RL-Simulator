
import { CONFIG } from '../config';
import { AgentState, Point, Obstacle, Reward, SensorData, Experience } from '../types';

export class Simulator {
  private obstacles: Obstacle[] = [];
  private rewards: Reward[] = [];
  private originalRewards: Reward[] = []; // Backup to restore map after tests
  private agents: AgentState[] = [];
  private currentStageIdx: number = 0;
  private attemptsAtLevel: number = 0;
  private successesAtLevel: number = 0;
  private totalRewardsThisEpisode: number = 0;
  private noveltyHistory: number[][] = [];
  private nextRewardId: number = 0;
  private isTestMode: boolean = false;

  constructor() {
    this.resetLevel();
  }

  public resetLevel(levelIdx: number = this.currentStageIdx, testMode: boolean = false) {
    this.isTestMode = testMode;
    this.currentStageIdx = levelIdx;
    const stage = CONFIG.CURRICULUM[this.currentStageIdx];
    this.obstacles = [];
    this.rewards = [];
    this.nextRewardId = 0;
    
    // 1. Spawn obstacles
    for (let i = 0; i < stage.obstacles; i++) {
      this.obstacles.push({
        x: Math.random() * (CONFIG.CANVAS_WIDTH - 100) + 50,
        y: Math.random() * (CONFIG.CANVAS_HEIGHT - 100) + 50,
        size: CONFIG.OBSTACLE_SIZE
      });
    }

    // 2. Spawn rewards
    for (let i = 0; i < stage.rewards; i++) {
      let x, y, tries = 0;
      const maxTries = 50;
      do {
        x = Math.random() * (CONFIG.CANVAS_WIDTH - 60) + 30;
        y = Math.random() * (CONFIG.CANVAS_HEIGHT - 60) + 30;
        tries++;
      } while (this.isOverlappingWithObstacle(x, y) && tries < maxTries);

      this.rewards.push({ x, y, id: this.nextRewardId++ });
    }

    this.originalRewards = JSON.parse(JSON.stringify(this.rewards));
    this.totalRewardsThisEpisode = this.rewards.length;
    const popSize = testMode ? 1 : CONFIG.POPULATION_SIZE;
    this.agents = Array.from({ length: popSize }, () => this.createAgent());
  }

  /**
   * Re-initializes agents and restores the reward set for a clean test run.
   */
  public startTestSession() {
    this.isTestMode = true;
    // Restore rewards from backup
    this.rewards = JSON.parse(JSON.stringify(this.originalRewards));
    this.totalRewardsThisEpisode = this.rewards.length;
    this.agents = [this.createAgent()];
  }

  private isOverlappingWithObstacle(x: number, y: number): boolean {
    const buffer = 5;
    const radius = CONFIG.REWARD_RADIUS + buffer;
    for (const obs of this.obstacles) {
      const halfSize = obs.size / 2;
      const closestX = Math.max(obs.x - halfSize, Math.min(x, obs.x + halfSize));
      const closestY = Math.max(obs.y - halfSize, Math.min(y, obs.y + halfSize));
      const distance = Math.sqrt((x - closestX) ** 2 + (y - closestY) ** 2);
      if (distance < radius) return true;
    }
    return false;
  }

  private createAgent(): AgentState {
    return {
      x: CONFIG.CANVAS_WIDTH / 2,
      y: CONFIG.CANVAS_HEIGHT / 2,
      angle: Math.random() * Math.PI * 2,
      speed: CONFIG.MAX_SPEED,
      angularVelocity: 0,
      isDead: false,
      sensors: [],
      rewardsCollected: 0,
      stepsAlive: 0,
      collectedRewardIds: []
    };
  }

  public step(actions: number[]): { rewards: number[], states: number[][], dones: boolean[], allCollected?: boolean } {
    const stepRewards: number[] = [];
    const stepStates: number[][] = [];
    const stepDones: boolean[] = [];

    for (let i = 0; i < this.agents.length; i++) {
      const agent = this.agents[i];
      if (agent.isDead) {
        stepRewards.push(0);
        stepStates.push(this.getAgentObservation(agent));
        stepDones.push(true);
        continue;
      }

      const action = actions[i];
      if (action === 0) agent.angle -= CONFIG.TURN_SPEED;
      if (action === 1) agent.angle += CONFIG.TURN_SPEED;
      
      const prevX = agent.x;
      const prevY = agent.y;
      agent.x += Math.cos(agent.angle) * agent.speed;
      agent.y += Math.sin(agent.angle) * agent.speed;
      agent.stepsAlive++;

      let rewardValue = CONFIG.REWARDS.TIME_STEP;
      let done = false;

      // Collisions
      if (agent.x < 0 || agent.x > CONFIG.CANVAS_WIDTH || agent.y < 0 || agent.y > CONFIG.CANVAS_HEIGHT) {
        rewardValue += CONFIG.REWARDS.WALL_COLLISION;
        done = true;
      }

      for (const obs of this.obstacles) {
        if (agent.x > obs.x - obs.size/2 && agent.x < obs.x + obs.size/2 &&
            agent.y > obs.y - obs.size/2 && agent.y < obs.y + obs.size/2) {
          rewardValue += CONFIG.REWARDS.OBSTACLE_COLLISION;
          done = true;
          break;
        }
      }

      // Reward Interaction
      const nearestRewardData = this.getNearestRewardWithIndex(agent);
      if (nearestRewardData) {
        const { reward, index } = nearestRewardData;
        const distToPrev = this.dist(prevX, prevY, reward.x, reward.y);
        const distToCurr = this.dist(agent.x, agent.y, reward.x, reward.y);
        rewardValue += (distToPrev - distToCurr) * CONFIG.REWARDS.APPROACH;

        if (distToCurr < CONFIG.COLLECTION_RADIUS) {
          rewardValue += CONFIG.REWARDS.COLLECT;
          agent.rewardsCollected++;
          
          if (this.isTestMode) {
            // In test mode, we physically remove the reward from the environment
            this.rewards.splice(index, 1);
          } else {
            // Training mode: track ID for reset logic
            agent.collectedRewardIds.push(reward.id);
            const agentsWhoFoundIt = this.agents.filter(a => a.collectedRewardIds.includes(reward.id)).length;
            if (agentsWhoFoundIt === CONFIG.POPULATION_SIZE) {
              this.agents.forEach(a => {
                a.collectedRewardIds = a.collectedRewardIds.filter(id => id !== reward.id);
              });
            }
          }
          
          // Win condition check
          if (agent.rewardsCollected >= (this.isTestMode ? this.totalRewardsThisEpisode : CONFIG.CURRICULUM[this.currentStageIdx].threshold)) {
            rewardValue += CONFIG.REWARDS.LEVEL_COMPLETE;
            this.successesAtLevel++;
            if (!this.isTestMode) done = true; 
          }
        }
      }

      agent.sensors = this.castSensors(agent);
      const minSensorDist = Math.min(...agent.sensors.map(s => s.distance));
      if (minSensorDist < 0.2) {
        rewardValue += CONFIG.REWARDS.PROXIMITY * (1 - minSensorDist / 0.2);
      }

      if (agent.stepsAlive > 1500) done = true;

      const stateVec = this.getAgentObservation(agent);
      rewardValue += this.calculateNovelty(stateVec) * CONFIG.REWARDS.NOVELTY;

      agent.isDead = done;
      stepRewards.push(rewardValue);
      stepStates.push(stateVec);
      stepDones.push(done);

      if (done && !this.isTestMode) {
        this.attemptsAtLevel++;
        this.checkCurriculumAdvance();
      }
    }

    const allCollected = this.isTestMode && this.rewards.length === 0;

    return { rewards: stepRewards, states: stepStates, dones: stepDones, allCollected };
  }

  private checkCurriculumAdvance() {
    const stage = CONFIG.CURRICULUM[this.currentStageIdx];
    if (this.attemptsAtLevel >= 10 && this.currentStageIdx < CONFIG.CURRICULUM.length - 1) {
      const successRate = this.successesAtLevel / this.attemptsAtLevel;
      if (successRate >= stage.minSuccessRate) {
        this.currentStageIdx++;
        this.attemptsAtLevel = 0;
        this.successesAtLevel = 0;
        this.resetLevel();
      }
    }
  }

  private calculateNovelty(state: number[]): number {
    if (this.noveltyHistory.length === 0) {
      this.noveltyHistory.push([...state]);
      return 1.0;
    }
    
    let minDist = Infinity;
    for (const hist of this.noveltyHistory) {
      let d = 0;
      for (let i = 0; i < state.length; i++) {
        d += Math.pow(state[i] - hist[i], 2);
      }
      minDist = Math.min(minDist, Math.sqrt(d));
    }

    this.noveltyHistory.push([...state]);
    if (this.noveltyHistory.length > 500) this.noveltyHistory.shift();
    
    return Math.min(minDist / 5, 1.0);
  }

  private castSensors(agent: AgentState): SensorData[] {
    const sensors: SensorData[] = [];
    const startAngle = agent.angle - CONFIG.SENSOR_ARC / 2;
    const step = CONFIG.SENSOR_ARC / (CONFIG.SENSOR_COUNT - 1);

    const availableRewards = this.isTestMode 
      ? this.rewards 
      : this.rewards.filter(r => !agent.collectedRewardIds.includes(r.id));

    for (let i = 0; i < CONFIG.SENSOR_COUNT; i++) {
      const angle = startAngle + i * step;
      let minHit = { distance: 1.0, type: 0, hit: 0 };
      const dx = Math.cos(angle);
      const dy = Math.sin(angle);
      
      const tValues = [
        -agent.x / dx, (CONFIG.CANVAS_WIDTH - agent.x) / dx,
        -agent.y / dy, (CONFIG.CANVAS_HEIGHT - agent.y) / dy
      ];
      for (const t of tValues) {
        if (t > 0 && t < CONFIG.SENSOR_LENGTH) {
          const hitX = agent.x + dx * t;
          const hitY = agent.y + dy * t;
          if (hitX >= -0.1 && hitX <= CONFIG.CANVAS_WIDTH + 0.1 && hitY >= -0.1 && hitY <= CONFIG.CANVAS_HEIGHT + 0.1) {
            const dist = t / CONFIG.SENSOR_LENGTH;
            if (dist < minHit.distance) minHit = { distance: dist, type: -1.0, hit: 1 };
          }
        }
      }

      for (const obs of this.obstacles) {
        const hit = this.rayBoxIntersection(agent.x, agent.y, dx, dy, obs.x - obs.size/2, obs.y - obs.size/2, obs.size, obs.size);
        if (hit && hit < minHit.distance) {
          minHit = { distance: hit, type: -0.3, hit: 1 };
        }
      }

      for (const rew of availableRewards) {
        const hit = this.rayCircleIntersection(agent.x, agent.y, dx, dy, rew.x, rew.y, CONFIG.REWARD_RADIUS);
        if (hit && hit < minHit.distance) {
          minHit = { distance: hit, type: 1.0, hit: 1 };
        }
      }

      sensors.push(minHit);
    }
    return sensors;
  }

  private rayBoxIntersection(px: number, py: number, dx: number, dy: number, x: number, y: number, w: number, h: number): number | null {
    let tmin = (x - px) / dx;
    let tmax = (x + w - px) / dx;
    if (tmin > tmax) [tmin, tmax] = [tmax, tmin];
    let tymin = (y - py) / dy;
    let tymax = (y + h - py) / dy;
    if (tymin > tymax) [tymin, tymax] = [tymax, tymin];
    if ((tmin > tymax) || (tymin > tmax)) return null;
    if (tymin > tmin) tmin = tymin;
    if (tymax < tmax) tmax = tymax;
    if (tmin < 0) return null;
    const dist = tmin / CONFIG.SENSOR_LENGTH;
    return dist < 1.0 ? dist : null;
  }

  private rayCircleIntersection(px: number, py: number, dx: number, dy: number, cx: number, cy: number, r: number): number | null {
    const ocX = px - cx;
    const ocY = py - cy;
    const b = 2 * (ocX * dx + ocY * dy);
    const c = ocX * ocX + ocY * ocY - r * r;
    const discriminant = b * b - 4 * c;
    if (discriminant < 0) return null;
    const t = (-b - Math.sqrt(discriminant)) / 2;
    if (t < 0) return null;
    const dist = t / CONFIG.SENSOR_LENGTH;
    return dist < 1.0 ? dist : null;
  }

  public getAgentObservation(agent: AgentState): number[] {
    const obs: number[] = [];
    if (agent.sensors.length === 0) agent.sensors = this.castSensors(agent);
    for (const s of agent.sensors) {
      obs.push(1 - s.distance, s.type, s.hit);
    }
    obs.push(Math.cos(agent.angle), Math.sin(agent.angle));
    const nearest = this.getNearestReward(agent);
    if (nearest) {
      const dx = nearest.x - agent.x;
      const dy = nearest.y - agent.y;
      const dist = Math.sqrt(dx*dx + dy*dy);
      const angle = Math.atan2(dy, dx) - agent.angle;
      obs.push(Math.min(dist / 500, 1.0), Math.cos(angle), Math.sin(angle));
    } else {
      obs.push(1.0, 0, 0);
    }
    obs.push(
      agent.rewardsCollected / (this.totalRewardsThisEpisode || 1),
      agent.speed / CONFIG.MAX_SPEED,
      agent.angularVelocity / Math.PI,
      Math.min(agent.stepsAlive / 1500, 1.0)
    );
    return obs;
  }

  private getNearestReward(agent: AgentState): Reward | null {
    const data = this.getNearestRewardWithIndex(agent);
    return data ? data.reward : null;
  }

  private getNearestRewardWithIndex(agent: AgentState): { reward: Reward, index: number } | null {
    const available = this.isTestMode 
      ? this.rewards 
      : this.rewards.filter(r => !agent.collectedRewardIds.includes(r.id));
    
    if (available.length === 0) return null;
    let minD = Infinity;
    let nearest = null;
    let nearestIdx = -1;
    
    for (let i = 0; i < available.length; i++) {
      const r = available[i];
      const d = this.dist(agent.x, agent.y, r.x, r.y);
      if (d < minD) {
        minD = d;
        nearest = r;
        nearestIdx = this.rewards.indexOf(r);
      }
    }
    return (nearest && nearestIdx !== -1) ? { reward: nearest, index: nearestIdx } : null;
  }

  private dist(x1: number, y1: number, x2: number, y2: number) {
    return Math.sqrt(Math.pow(x2 - x1, 2) + Math.pow(y2 - y1, 2));
  }

  public getAgents() { return this.agents; }
  public getObstacles() { return this.obstacles; }
  public getRewards() { return this.rewards; }
  public getLevel() { return this.currentStageIdx; }
  public getSuccessRate() { return this.attemptsAtLevel > 0 ? this.successesAtLevel / this.attemptsAtLevel : 0; }
  
  public addObstacle(x: number, y: number) { this.obstacles.push({ x, y, size: CONFIG.OBSTACLE_SIZE }); this.syncBackup(); }
  public addReward(x: number, y: number) { 
    if (!this.isOverlappingWithObstacle(x, y)) {
      this.rewards.push({ x, y, id: this.nextRewardId++ }); 
      this.syncBackup();
    }
  }
  public removeAt(x: number, y: number) {
    this.obstacles = this.obstacles.filter(o => Math.abs(o.x - x) > 20 || Math.abs(o.y - y) > 20);
    this.rewards = this.rewards.filter(r => Math.abs(r.x - x) > 15 || Math.abs(r.y - y) > 15);
    this.syncBackup();
  }
  public clearMap() { this.obstacles = []; this.rewards = []; this.originalRewards = []; this.totalRewardsThisEpisode = 0; }
  
  private syncBackup() {
    this.originalRewards = JSON.parse(JSON.stringify(this.rewards));
    this.totalRewardsThisEpisode = this.rewards.length;
  }

  public exportMap() { 
    return JSON.stringify({ 
      obstacles: this.obstacles, 
      rewards: this.originalRewards, // Export the original layout
      level: this.currentStageIdx 
    }, null, 2); 
  }

  public importMap(json: string) {
    try {
      const data = JSON.parse(json);
      this.obstacles = data.obstacles || [];
      this.originalRewards = data.rewards || [];
      this.rewards = JSON.parse(JSON.stringify(this.originalRewards));
      this.currentStageIdx = data.level || 0;
      this.rewards.forEach((r, idx) => r.id = idx);
      this.nextRewardId = this.rewards.length;
      this.totalRewardsThisEpisode = this.rewards.length;
      
      // Reset agents to starting position on new map import
      this.agents = this.agents.map(() => this.createAgent());
    } catch (e) {
      console.error("Failed to import map:", e);
      throw e;
    }
  }

  public resetDeadAgents() {
    for (let i = 0; i < this.agents.length; i++) {
      if (this.agents[i].isDead) {
        this.agents[i] = this.createAgent();
      }
    }
  }
}
